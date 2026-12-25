(function () {
    'use strict';

    var API = {
        predict: '/api/predict',
        teamStats: '/api/team_stats',
        predictions: '/api/predictions'
    };

    var TEAM_FIELDS = {
        ipl: ['team1', 'team2'],
        football: ['home_team', 'away_team'],
        nba: ['home_team', 'away_team']
    };

    var NETWORK_ERROR = 'The server could not be reached. Check that the app is running, then try again.';
    var NETWORK_ERROR_LOG = 'The log could not be loaded because the server could not be reached. Try again.';

    var root = document.querySelector('[data-predictor]');
    if (!root) {
        return;
    }

    var tabs = Array.prototype.slice.call(root.querySelectorAll('[role="tab"]'));
    var tablist = root.querySelector('[data-tablist]');
    var panels = Array.prototype.slice.call(root.querySelectorAll('[data-sport-panel]'));
    var formMessage = document.getElementById('form-message');
    var resultStatus = document.getElementById('result-status');
    var resultEmpty = document.getElementById('result-empty');
    var resultBody = document.getElementById('result-body');
    var logRows = document.getElementById('log-rows');
    var logStatus = document.getElementById('log-status');
    var logEmpty = document.getElementById('log-empty');
    var logMore = document.getElementById('log-more');
    var logHeading = document.getElementById('log-heading');
    var dialog = document.getElementById('outcome-dialog');
    var outcomeForm = document.getElementById('outcome-form');
    var outcomeMatch = document.getElementById('outcome-match');
    var outcomeLabel1 = document.getElementById('outcome-label1');
    var outcomeLabel2 = document.getElementById('outcome-label2');
    var outcomeScore1 = document.getElementById('outcome-score1');
    var outcomeScore2 = document.getElementById('outcome-score2');
    var outcomePreview = document.getElementById('outcome-preview');
    var outcomeMessage = document.getElementById('outcome-message');
    var outcomeSave = document.getElementById('outcome-save');
    var outcomeCancel = document.getElementById('outcome-cancel');

    var sportNames = {};
    tabs.forEach(function (tab) {
        sportNames[tab.dataset.sport] = tab.textContent.trim();
    });

    var forms = {};
    panels.forEach(function (panel) {
        var form = panel.querySelector('form');
        if (form) {
            forms[panel.dataset.sportPanel] = form;
        }
    });

    var activeSport = root.dataset.selectedSport;
    if (!sportNames[activeSport]) {
        activeSport = 'ipl';
    }

    /* Small helpers. Text always goes through textContent. */

    function el(tag, className, text) {
        var node = document.createElement(tag);
        if (className) {
            node.className = className;
        }
        if (text !== undefined && text !== null) {
            node.textContent = String(text);
        }
        return node;
    }

    function option(value, text) {
        var node = el('option', '', text);
        node.value = value;
        return node;
    }

    function clear(node) {
        while (node.firstChild) {
            node.removeChild(node.firstChild);
        }
    }

    function isNumber(value) {
        return typeof value === 'number' && isFinite(value);
    }

    function formatPercent(value) {
        return isNumber(value) ? value.toFixed(1) + '%' : 'not available';
    }

    function formatScore(value) {
        return isNumber(value) ? value.toFixed(1) : 'not available';
    }

    function formatStamp(value) {
        if (typeof value !== 'string') {
            return '';
        }
        var date = new Date(value);
        return isNaN(date.getTime()) ? value : date.toLocaleString();
    }

    function dataSentence(source) {
        if (source === 'simulated') {
            return 'The matches are simulated. They say nothing about the real teams.';
        }
        return 'The matches were imported from a file supplied on this server.';
    }

    function newKey() {
        if (window.crypto && typeof window.crypto.randomUUID === 'function') {
            return window.crypto.randomUUID();
        }
        var bytes = new Uint8Array(16);
        window.crypto.getRandomValues(bytes);
        return Array.prototype.map.call(bytes, function (b) {
            return ('0' + b.toString(16)).slice(-2);
        }).join('');
    }

    function readBody(response) {
        return response.json().catch(function () {
            return null;
        });
    }

    function showMessage(text) {
        formMessage.textContent = text || '';
        formMessage.hidden = !text;
    }

    function showDialogMessage(text) {
        outcomeMessage.textContent = text || '';
        outcomeMessage.hidden = !text;
    }

    function field(form, name) {
        return form.querySelector('[name="' + name + '"]');
    }

    function teamsOf(form) {
        return TEAM_FIELDS[form.dataset.sport].map(function (name) {
            return field(form, name).value;
        });
    }

    function teamsSame(form) {
        var teams = teamsOf(form);
        return teams[0] !== '' && teams[0] === teams[1];
    }

    function labelOf(form, control) {
        var label = form.querySelector('label[for="' + control.id + '"]');
        return label ? label.textContent.trim() : control.name;
    }

    /* Form state */

    function updateForm(form) {
        var hint = form.querySelector('.team-hint');
        var same = teamsSame(form);
        hint.hidden = !same;
        hint.textContent = same ? 'Choose two different teams.' : '';
        form.querySelector('[data-submit]').disabled = form.dataset.busy === 'true' || same;
    }

    function setBusy(form, busy) {
        form.dataset.busy = busy ? 'true' : 'false';
        form.setAttribute('aria-busy', busy ? 'true' : 'false');
        form.querySelector('[data-submit]').textContent = busy ? 'Estimating...' : 'Estimate the result';
        updateForm(form);
    }

    function syncToss(form) {
        if (form.dataset.sport !== 'ipl') {
            return;
        }
        var select = field(form, 'toss_winner');
        var previous = select.value;
        var teams = teamsOf(form).filter(function (team, index, all) {
            return team !== '' && all.indexOf(team) === index;
        });
        clear(select);
        select.appendChild(option('', teams.length === 2 ? 'Choose the toss winner' : 'Choose both teams first'));
        teams.forEach(function (team) {
            select.appendChild(option(team, team));
        });
        select.value = teams.indexOf(previous) !== -1 ? previous : '';
    }

    function snapshot(form) {
        var teams = teamsOf(form);
        return { sport: form.dataset.sport, team1: teams[0], team2: teams[1] };
    }

    function isCurrent(snap) {
        var form = forms[snap.sport];
        if (!form || activeSport !== snap.sport) {
            return false;
        }
        var teams = teamsOf(form);
        return teams[0] === snap.team1 && teams[1] === snap.team2;
    }

    /* Averages from /api/team_stats */

    var statsControllers = {};

    function hasOption(select, value) {
        return Array.prototype.some.call(select.options, function (node) {
            return node.value === value;
        });
    }

    function applyStats(form, data) {
        if (!data || typeof data !== 'object') {
            return '';
        }
        if (form.dataset.sport === 'ipl') {
            var venue = field(form, 'venue');
            if (typeof data.suggested_venue === 'string' && hasOption(venue, data.suggested_venue)) {
                venue.value = data.suggested_venue;
                return 'Venue suggested for team 1.';
            }
            return '';
        }
        var changed = false;
        Array.prototype.forEach.call(form.querySelectorAll('input[type="number"][name]'), function (input) {
            var value = data[input.name];
            if (isNumber(value) && input.dataset.touched !== 'true') {
                input.value = String(value);
                changed = true;
            }
        });
        return changed ? 'Averages for the home team are loaded. Fields you changed are kept.' : '';
    }

    function refreshStats(form) {
        var sport = form.dataset.sport;
        var note = form.querySelector('.stats-note');
        if (statsControllers[sport]) {
            statsControllers[sport].abort();
            statsControllers[sport] = null;
        }
        note.textContent = '';
        var teams = teamsOf(form);
        if (!teams[0] || !teams[1] || teams[0] === teams[1]) {
            return;
        }
        var controller = new AbortController();
        statsControllers[sport] = controller;
        note.textContent = 'Loading the averages for these teams...';
        var query = new URLSearchParams({ sport: sport, team1: teams[0], team2: teams[1] }).toString();
        fetch(API.teamStats + '?' + query, {
            credentials: 'same-origin',
            headers: { Accept: 'application/json' },
            signal: controller.signal
        }).then(function (response) {
            if (!response.ok) {
                throw new Error('status ' + response.status);
            }
            return response.json();
        }).then(function (data) {
            if (controller.signal.aborted) {
                return;
            }
            var current = teamsOf(form);
            if (activeSport !== sport || current[0] !== teams[0] || current[1] !== teams[1]) {
                return;
            }
            note.textContent = applyStats(form, data);
        }).catch(function () {
            if (controller.signal.aborted) {
                return;
            }
            note.textContent = 'The averages could not be loaded. The current values are kept.';
        });
    }

    function onTeamsChanged(form) {
        syncToss(form);
        updateForm(form);
        refreshStats(form);
    }

    /* Validation and submission */

    function collect(form) {
        var payload = { sport: form.dataset.sport };
        var problem = null;
        var problemControl = null;

        function fail(text, control) {
            if (!problem) {
                problem = text;
                problemControl = control;
            }
        }

        if (teamsSame(form)) {
            fail('Choose two different teams.', field(form, TEAM_FIELDS[form.dataset.sport][1]));
        }

        Array.prototype.forEach.call(form.querySelectorAll('select[name], input[type="number"][name]'), function (control) {
            var label = labelOf(form, control);
            if (control.tagName === 'SELECT') {
                if (!control.value) {
                    fail('Choose ' + label.toLowerCase() + '.', control);
                    return;
                }
                if (control.name === 'toss_winner') {
                    var teams = teamsOf(form);
                    if (teams.indexOf(control.value) === -1) {
                        fail('Choose the toss winner from the two teams.', control);
                        return;
                    }
                }
                payload[control.name] = control.value;
                return;
            }
            var value = control.valueAsNumber;
            var min = Number(control.min);
            var max = Number(control.max);
            if (!isNumber(value)) {
                fail(label + ' must be a number.', control);
            } else if (value < min || value > max) {
                fail(label + ' must be from ' + min + ' to ' + max + '.', control);
            } else if (control.dataset.integer === 'true' && !Number.isInteger(value)) {
                fail(label + ' must be a whole number.', control);
            }
            payload[control.name] = value;
        });

        return { payload: payload, error: problem, control: problemControl };
    }

    var keyState = { key: null, body: null, done: false };

    function keyFor(body) {
        if (!keyState.key || keyState.done || keyState.body !== body) {
            keyState.key = newKey();
            keyState.body = body;
            keyState.done = false;
        }
        return keyState.key;
    }

    function messageFor(status, data) {
        var serverText = data && typeof data.error === 'string' ? data.error : '';
        if (status === 400) {
            return serverText || 'The server did not accept these values. Check the form and try again.';
        }
        if (status === 409) {
            return 'This estimate clashes with an earlier request. Run the estimate again.';
        }
        if (status === 503) {
            return 'No model is available for this sport right now, so no estimate can be made. The server log says why.';
        }
        return 'The server could not complete the estimate (status ' + status + '). Try again.';
    }

    function handlePredictResponse(form, snap, response, data) {
        setBusy(form, false);
        if (response.ok && data && typeof data === 'object' && !Array.isArray(data)) {
            keyState.done = true;
            showMessage('');
            if (isCurrent(snap)) {
                renderResult(data);
            } else {
                showMessage('The sport or the teams changed while the estimate was running, so its result is not shown. It is still stored in the log.');
            }
            loadLog('first');
            return;
        }
        if (response.status === 409) {
            keyState.done = true;
        }
        showMessage(messageFor(response.status, data));
    }

    function onSubmit(event) {
        var form = event.currentTarget;
        event.preventDefault();
        if (form.dataset.busy === 'true') {
            return;
        }
        var checked = collect(form);
        Array.prototype.forEach.call(form.querySelectorAll('[aria-invalid]'), function (node) {
            node.removeAttribute('aria-invalid');
        });
        if (checked.error) {
            showMessage(checked.error);
            if (checked.control) {
                checked.control.setAttribute('aria-invalid', 'true');
                checked.control.focus();
            }
            return;
        }
        showMessage('');
        var body = JSON.stringify(checked.payload);
        var key = keyFor(body);
        var snap = snapshot(form);
        setBusy(form, true);
        fetch(API.predict, {
            method: 'POST',
            credentials: 'same-origin',
            headers: {
                'Content-Type': 'application/json',
                Accept: 'application/json',
                'Idempotency-Key': key
            },
            body: body
        }).then(function (response) {
            return readBody(response).then(function (data) {
                handlePredictResponse(form, snap, response, data);
            });
        }, function () {
            setBusy(form, false);
            showMessage(NETWORK_ERROR);
        });
    }

    /* Result */

    function clearResult() {
        clear(resultBody);
        resultBody.hidden = true;
        resultEmpty.hidden = false;
        resultStatus.textContent = '';
    }

    function scoreItem(name, value) {
        var wrap = el('div');
        wrap.appendChild(el('dt', '', name));
        wrap.appendChild(el('dd', 'score-value', formatScore(value)));
        return wrap;
    }

    function renderResult(d) {
        var sport = d.sport || activeSport;
        var name = sportNames[sport] || sport;
        var team1 = d.team1 === undefined ? '' : String(d.team1);
        var team2 = d.team2 === undefined ? '' : String(d.team2);
        var body = document.createDocumentFragment();

        var head = el('div', 'result-head');
        head.appendChild(el('p', 'eyebrow', name));
        head.appendChild(el('p', 'winner', d.predicted_winner));
        var chance = el('p', 'chance');
        chance.appendChild(el('span', 'big-num', formatPercent(d.win_probability)));
        chance.appendChild(el('span', 'chance-label', 'estimated chance that this side wins'));
        head.appendChild(chance);
        head.appendChild(el('p', 'match-line', team1 + ' against ' + team2));
        body.appendChild(head);

        body.appendChild(el('h3', '', 'Probability of each outcome'));
        var list = el('ul', 'prob-list');
        (Array.isArray(d.probabilities) ? d.probabilities : []).forEach(function (item) {
            var row = el('li', 'prob-item');
            row.appendChild(el('span', 'prob-label', item.label));
            row.appendChild(el('span', 'prob-value', formatPercent(item.percent)));
            var bar = el('progress');
            bar.max = 100;
            bar.value = isNumber(item.percent) ? Math.max(0, Math.min(100, item.percent)) : 0;
            bar.setAttribute('aria-hidden', 'true');
            row.appendChild(bar);
            list.appendChild(row);
        });
        body.appendChild(list);

        var details = d.expected_details || {};
        body.appendChild(el('h3', '', details.label || 'Expected score'));
        var pair = el('dl', 'score-pair');
        pair.appendChild(scoreItem(team1, details.team1_val));
        pair.appendChild(scoreItem(team2, details.team2_val));
        body.appendChild(pair);
        body.appendChild(el('p', 'note', typeof d.expected_note === 'string' && d.expected_note
            ? d.expected_note
            : 'Expected scores are averages from the model. They can point to a different side from the predicted winner, and the app does not adjust them.'));
        if (d.expected_score) {
            body.appendChild(el('p', 'note', d.expected_score));
        }

        body.appendChild(el('h3', '', 'What this estimate is'));
        body.appendChild(el('p', '', d.mode_text || ''));
        body.appendChild(el('p', '', dataSentence(d.data_source)));
        body.appendChild(el('p', '', d.comparison_text || ''));

        var facts = el('dl', 'facts');
        [
            ['Model', d.model_name],
            ['Model version', d.model_version],
            ['Accuracy on the test part', isNumber(d.model_accuracy) ? d.model_accuracy.toFixed(1) + '%' : 'not available'],
            ['Data source', d.data_source]
        ].forEach(function (pairItem) {
            var wrap = el('div');
            wrap.appendChild(el('dt', '', pairItem[0]));
            wrap.appendChild(el('dd', '', pairItem[1] === undefined ? 'not available' : pairItem[1]));
            facts.appendChild(wrap);
        });
        body.appendChild(facts);

        body.appendChild(el('h3', '', 'Recent meetings'));
        var history = Array.isArray(d.history) ? d.history : [];
        if (!history.length) {
            body.appendChild(el('p', 'note', 'No earlier meetings between these teams are in the data.'));
        } else {
            var scroll = el('div', 'table-scroll');
            scroll.setAttribute('role', 'region');
            scroll.setAttribute('aria-label', 'Recent meetings');
            scroll.tabIndex = 0;
            var table = el('table', 'data-table');
            var thead = el('thead');
            var headRow = el('tr');
            ['Match', 'Winner', 'Score', 'Played on'].forEach(function (label) {
                headRow.appendChild(el('th', '', label));
            });
            thead.appendChild(headRow);
            table.appendChild(thead);
            var tbody = el('tbody');
            history.forEach(function (meeting) {
                var row = el('tr');
                row.appendChild(el('td', '', meeting.team1 + ' v ' + meeting.team2));
                row.appendChild(el('td', '', meeting.winner));
                row.appendChild(el('td', 'num', meeting.score));
                row.appendChild(el('td', '', meeting.played_on ? meeting.played_on : 'Date not recorded'));
                tbody.appendChild(row);
            });
            table.appendChild(tbody);
            scroll.appendChild(table);
            body.appendChild(scroll);
        }

        clear(resultBody);
        resultBody.appendChild(body);
        resultBody.hidden = false;
        resultEmpty.hidden = true;
        resultStatus.textContent = 'Estimate ready for ' + name + '. Predicted winner: ' + String(d.predicted_winner) +
            ', with a chance of ' + formatPercent(d.win_probability) + '.';
    }

    /* Sport tabs */

    function activate(key, moveFocus) {
        if (key === activeSport) {
            if (moveFocus) {
                tabs.forEach(function (tab) {
                    if (tab.dataset.sport === key) {
                        tab.focus();
                    }
                });
            }
            return;
        }
        activeSport = key;
        tabs.forEach(function (tab) {
            var on = tab.dataset.sport === key;
            tab.setAttribute('aria-selected', on ? 'true' : 'false');
            tab.tabIndex = on ? 0 : -1;
            if (on && moveFocus) {
                tab.focus();
            }
        });
        panels.forEach(function (panel) {
            panel.hidden = panel.dataset.sportPanel !== key;
        });
        showMessage('');
        clearResult();
        var url = new URL(window.location.href);
        url.searchParams.set('sport', key);
        window.history.replaceState(null, '', url.pathname + url.search);
    }

    tabs.forEach(function (tab) {
        tab.addEventListener('click', function () {
            activate(tab.dataset.sport, false);
        });
    });

    tablist.addEventListener('keydown', function (event) {
        var index = tabs.indexOf(document.activeElement);
        if (index === -1) {
            return;
        }
        var next = null;
        if (event.key === 'ArrowRight') {
            next = (index + 1) % tabs.length;
        } else if (event.key === 'ArrowLeft') {
            next = (index - 1 + tabs.length) % tabs.length;
        } else if (event.key === 'Home') {
            next = 0;
        } else if (event.key === 'End') {
            next = tabs.length - 1;
        }
        if (next === null) {
            return;
        }
        event.preventDefault();
        activate(tabs[next].dataset.sport, true);
    });

    /* Forms */

    Object.keys(forms).forEach(function (sport) {
        var form = forms[sport];
        form.dataset.busy = 'false';
        form.addEventListener('change', function (event) {
            if (TEAM_FIELDS[sport].indexOf(event.target.name) !== -1) {
                onTeamsChanged(form);
            } else {
                updateForm(form);
            }
        });
        form.addEventListener('input', function (event) {
            if (event.target.type === 'number') {
                event.target.dataset.touched = 'true';
            }
        });
        form.addEventListener('submit', onSubmit);
        syncToss(form);
        updateForm(form);
    });

    /* Prediction log */

    var logState = { cursor: null, request: 0, busy: false, loaded: false, entries: {} };

    function outcomeText(entry) {
        var outcome = entry.outcome || {};
        var text;
        if (outcome.outcome === 'Draw') {
            text = 'Draw';
        } else {
            text = (outcome.outcome === 'B' ? entry.team2 : entry.team1) + ' won';
        }
        if (isNumber(outcome.team1_score) && isNumber(outcome.team2_score)) {
            text += ', ' + outcome.team1_score + ' to ' + outcome.team2_score;
        }
        return text;
    }

    function cell(text, className) {
        return el('td', className, text === undefined || text === null ? '' : text);
    }

    function buildRow(entry) {
        var row = el('tr');
        row.dataset.id = String(entry.prediction_id);
        row.appendChild(cell(formatStamp(entry.created_at)));
        row.appendChild(cell(sportNames[entry.sport] || entry.sport));
        row.appendChild(cell(entry.team1 + ' v ' + entry.team2));
        row.appendChild(cell(entry.predicted_winner));
        row.appendChild(cell(formatPercent(entry.win_probability), 'num'));
        row.appendChild(cell(entry.model_version));
        var last = el('td');
        if (entry.outcome) {
            last.textContent = outcomeText(entry);
        } else {
            var button = el('button', 'button button-quiet button-small', 'Record result');
            button.type = 'button';
            button.dataset.record = String(entry.prediction_id);
            button.setAttribute('aria-label', 'Record result for ' + entry.team1 + ' v ' + entry.team2);
            last.appendChild(button);
        }
        row.appendChild(last);
        return row;
    }

    function refreshRow(id) {
        var old = logRows.querySelector('tr[data-id="' + String(id) + '"]');
        var entry = logState.entries[id];
        if (old && entry) {
            logRows.replaceChild(buildRow(entry), old);
        }
    }

    function updateLogControls() {
        var count = logRows.children.length;
        logMore.hidden = logState.cursor === null;
        logMore.disabled = logState.busy;
        logEmpty.hidden = !(logState.loaded && count === 0);
    }

    function loadLog(mode) {
        var more = mode === 'more';
        if (more && (logState.cursor === null || logState.busy)) {
            return;
        }
        if (!more) {
            logState.cursor = null;
            logState.entries = {};
            logState.loaded = false;
            clear(logRows);
        }
        logState.request += 1;
        var requestId = logState.request;
        logState.busy = true;
        logStatus.textContent = 'Loading the log...';
        updateLogControls();
        var url = API.predictions;
        if (more) {
            url += '?before=' + encodeURIComponent(String(logState.cursor));
        }
        fetch(url, {
            credentials: 'same-origin',
            headers: { Accept: 'application/json' }
        }).then(function (response) {
            return readBody(response).then(function (data) {
                if (requestId !== logState.request) {
                    return;
                }
                logState.busy = false;
                if (!response.ok || !data || !Array.isArray(data.predictions)) {
                    logStatus.textContent = response.ok
                        ? 'The log could not be read. Try again.'
                        : 'The log could not be loaded (status ' + response.status + '). Try again.';
                    updateLogControls();
                    return;
                }
                data.predictions.forEach(function (entry) {
                    logState.entries[entry.prediction_id] = entry;
                    logRows.appendChild(buildRow(entry));
                });
                logState.cursor = data.next_before === undefined ? null : data.next_before;
                logState.loaded = true;
                logStatus.textContent = '';
                updateLogControls();
            });
        }, function () {
            if (requestId !== logState.request) {
                return;
            }
            logState.busy = false;
            logStatus.textContent = NETWORK_ERROR_LOG;
            updateLogControls();
        });
    }

    logMore.addEventListener('click', function () {
        loadLog('more');
    });

    logRows.addEventListener('click', function (event) {
        var button = event.target.closest('button[data-record]');
        if (!button) {
            return;
        }
        var entry = logState.entries[button.dataset.record];
        if (entry) {
            openOutcome(entry, button);
        }
    });

    /* Outcome dialog */

    var dialogState = { entry: null, trigger: null, busy: false };

    function setDialogBusy(busy) {
        dialogState.busy = busy;
        outcomeSave.disabled = busy;
        outcomeCancel.disabled = busy;
        outcomeScore1.disabled = busy;
        outcomeScore2.disabled = busy;
        outcomeSave.textContent = busy ? 'Saving...' : 'Save the result';
    }

    function readScores() {
        var values = [outcomeScore1.valueAsNumber, outcomeScore2.valueAsNumber];
        var valid = values.every(function (value) {
            return Number.isInteger(value) && value >= 0 && value <= 999;
        });
        if (!valid) {
            return { ok: false, error: 'Enter both scores as whole numbers from 0 to 999.' };
        }
        return { ok: true, s1: values[0], s2: values[1] };
    }

    function decide(entry, s1, s2) {
        if (s1 > s2) {
            return { outcome: 'A', text: entry.team1 + ' won, ' + s1 + ' to ' + s2 + '.' };
        }
        if (s2 > s1) {
            return { outcome: 'B', text: entry.team2 + ' won, ' + s2 + ' to ' + s1 + '.' };
        }
        if (entry.sport === 'football') {
            return { outcome: 'Draw', text: 'Draw, ' + s1 + ' each.' };
        }
        return { error: (sportNames[entry.sport] || entry.sport) + ' matches cannot end level. Change one of the scores.' };
    }

    function updatePreview() {
        var entry = dialogState.entry;
        var scores = readScores();
        if (!entry || !scores.ok) {
            outcomePreview.textContent = '';
            return;
        }
        var decision = decide(entry, scores.s1, scores.s2);
        outcomePreview.textContent = decision.error ? decision.error : decision.text;
    }

    function openOutcome(entry, trigger) {
        dialogState.entry = entry;
        dialogState.trigger = trigger;
        outcomeMatch.textContent = (sportNames[entry.sport] || entry.sport) + ': ' + entry.team1 + ' v ' + entry.team2 + '.';
        outcomeLabel1.textContent = entry.team1 + ' score';
        outcomeLabel2.textContent = entry.team2 + ' score';
        outcomeScore1.value = '';
        outcomeScore2.value = '';
        outcomePreview.textContent = '';
        showDialogMessage('');
        setDialogBusy(false);
        if (typeof dialog.showModal === 'function') {
            dialog.showModal();
            outcomeScore1.focus();
        }
    }

    function outcomeErrorMessage(status, data) {
        if (status === 400) {
            return (data && typeof data.error === 'string' && data.error) || 'The server did not accept this result. Check the scores.';
        }
        if (status === 404) {
            return 'This prediction could not be found. The log will be refreshed.';
        }
        return 'The result could not be saved (status ' + status + '). Try again.';
    }

    outcomeScore1.addEventListener('input', updatePreview);
    outcomeScore2.addEventListener('input', updatePreview);

    outcomeCancel.addEventListener('click', function () {
        if (!dialogState.busy) {
            dialog.close();
        }
    });

    dialog.addEventListener('cancel', function (event) {
        if (dialogState.busy) {
            event.preventDefault();
        }
    });

    dialog.addEventListener('close', function () {
        var trigger = dialogState.trigger;
        dialogState.entry = null;
        dialogState.trigger = null;
        if (trigger && trigger.isConnected) {
            trigger.focus();
        } else {
            logHeading.focus();
        }
    });

    outcomeForm.addEventListener('submit', function (event) {
        event.preventDefault();
        var entry = dialogState.entry;
        if (dialogState.busy || !entry) {
            return;
        }
        var scores = readScores();
        if (!scores.ok) {
            showDialogMessage(scores.error);
            return;
        }
        var decision = decide(entry, scores.s1, scores.s2);
        if (decision.error) {
            showDialogMessage(decision.error);
            return;
        }
        showDialogMessage('');
        setDialogBusy(true);
        fetch(API.predictions + '/' + encodeURIComponent(String(entry.prediction_id)) + '/outcome', {
            method: 'POST',
            credentials: 'same-origin',
            headers: {
                'Content-Type': 'application/json',
                Accept: 'application/json'
            },
            body: JSON.stringify({
                outcome: decision.outcome,
                team1_score: scores.s1,
                team2_score: scores.s2
            })
        }).then(function (response) {
            return readBody(response).then(function (data) {
                setDialogBusy(false);
                if (response.ok) {
                    entry.outcome = {
                        outcome: decision.outcome,
                        team1_score: scores.s1,
                        team2_score: scores.s2
                    };
                    refreshRow(entry.prediction_id);
                    logStatus.textContent = 'Result recorded for ' + entry.team1 + ' v ' + entry.team2 + '.';
                    dialog.close();
                    return;
                }
                if (response.status === 409) {
                    dialog.close();
                    logStatus.textContent = 'A result was already recorded for that prediction. The log has been refreshed.';
                    loadLog('first');
                    return;
                }
                showDialogMessage(outcomeErrorMessage(response.status, data));
            });
        }, function () {
            setDialogBusy(false);
            showDialogMessage('The result could not be saved because the server could not be reached. Try again.');
        });
    });

    loadLog('first');
})();
