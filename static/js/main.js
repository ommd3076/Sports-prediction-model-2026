/**
 * SPORTSPREDICT — Main Application Logic
 * Preserves all original functionality + adds anime.js choreography
 */
document.addEventListener('DOMContentLoaded', function() {
    'use strict';

    // Init scroll reveals
    if (window.ArenaScroll) ArenaScroll.init();

    // DOM Ref
    var tabBtns = document.querySelectorAll('.tab-btn');
    var sportInput = document.getElementById('sport-input');
    var formFields = document.querySelectorAll('.sport-form-fields');
    var form = document.getElementById('prediction-form');
    var submitBtn = document.getElementById('predict-submit-btn');
    var placeholder = document.getElementById('prediction-placeholder');
    var resultCard = document.getElementById('prediction-result-card');
    var resultSpinner = document.getElementById('result-spinner');
    var resultContent = document.getElementById('result-content');
    var resultWinner = document.getElementById('result-winner-team');
    var resultProb = document.getElementById('result-win-prob');
    var probRing = document.getElementById('prob-ring-indicator');
    var scoreT1Name = document.getElementById('score-team1-name');
    var scoreT2Name = document.getElementById('score-team2-name');
    var scoreT1Val = document.getElementById('score-team1-val');
    var scoreT2Val = document.getElementById('score-team2-val');
    var scoreText = document.getElementById('result-score-text');
    var scoreTitle = document.getElementById('score-val-label');
    var resultModel = document.getElementById('result-model-name');
    var resultAcc = document.getElementById('result-model-acc');
    var histRows = document.getElementById('result-history-rows');

    // ── Tabs ──
    tabBtns.forEach(function(btn) {
        btn.addEventListener('click', function() {
            if (btn.classList.contains('active')) return;
            var sport = btn.getAttribute('data-sport');
            tabBtns.forEach(function(b) { b.classList.remove('active'); });
            btn.classList.add('active');
            sportInput.value = sport;

            var curr = null, next = null;
            formFields.forEach(function(f) {
                if (!f.classList.contains('hidden')) curr = f;
                if (f.id === 'fields-' + sport) next = f;
            });
            if (curr) curr.classList.add('hidden');
            if (next) next.classList.remove('hidden');
            placeholder && placeholder.classList.remove('hidden');
            resultCard && resultCard.classList.add('hidden');
            validate();
        });
    });

    // ── Sliders ──
    [
        { id: 'fb-possession', out: 'fb-possession-val', s: '%' },
        { id: 'fb-shots', out: 'fb-shots-val', s: '' },
        { id: 'nba-rebounds', out: 'nba-rebounds-val', s: '' },
        { id: 'nba-assists', out: 'nba-assists-val', s: '' },
        { id: 'nba-shooting', out: 'nba-shooting-val', s: '%' }
    ].forEach(function(sl) {
        var el = document.getElementById(sl.id);
        var out = document.getElementById(sl.out);
        if (el && out) el.addEventListener('input', function() { out.textContent = el.value + sl.s; });
    });

    // ── Team selects ──
    document.querySelectorAll('.team-select').forEach(function(sel) {
        sel.addEventListener('change', function() {
            var container = sel.closest('.sport-form-fields');
            var sels = container.querySelectorAll('.team-select');
            if (sels.length === 2) {
                var v1 = sels[0].value, v2 = sels[1].value;
                if (v1 && v2 && v1 === v2) {
                    if (window.ArenaAnim) ArenaAnim.shake(sel);
                    sel.value = '';
                }
            }
            var sport = sportInput.value;
            if (sport === 'ipl') { updateToss(); fetchVenue(); }
            else { fetchStats(sport); }
            validate();
        });
    });

    function updateToss() {
        var t1 = document.getElementById('ipl-team1').value;
        var t2 = document.getElementById('ipl-team2').value;
        var sel = document.getElementById('ipl-toss');
        var cur = sel.value;
        sel.innerHTML = '<option value="" disabled selected>Choose Toss Winner</option>';
        if (t1 && t2) {
            var o1 = document.createElement('option'); o1.value = t1; o1.textContent = t1;
            var o2 = document.createElement('option'); o2.value = t2; o2.textContent = t2;
            sel.appendChild(o1); sel.appendChild(o2);
            sel.value = (cur === t1 || cur === t2) ? cur : t1;
            sel.disabled = false;
        } else { sel.disabled = true; }
    }

    function fetchVenue() {
        var t1 = document.getElementById('ipl-team1').value;
        var t2 = document.getElementById('ipl-team2').value;
        if (!t1 || !t2) return;
        fetch('/api/team_stats?sport=ipl&team1=' + encodeURIComponent(t1) + '&team2=' + encodeURIComponent(t2))
            .then(function(r) { return r.json(); })
            .then(function(d) { if (d.suggested_venue) document.getElementById('ipl-venue').value = d.suggested_venue; })
            .catch(function(e) { console.error('Venue error:', e); });
    }

    function fetchStats(sport) {
        var t1, t2, box;
        if (sport === 'football') { t1 = document.getElementById('fb-home').value; t2 = document.getElementById('fb-away').value; box = document.getElementById('fb-stats-loading-box'); }
        else { t1 = document.getElementById('nba-home').value; t2 = document.getElementById('nba-away').value; box = document.getElementById('nba-stats-loading-box'); }
        if (!t1 || !t2) return;
        box.classList.remove('hidden');
        fetch('/api/team_stats?sport=' + sport + '&team1=' + encodeURIComponent(t1) + '&team2=' + encodeURIComponent(t2))
            .then(function(r) { return r.json(); })
            .then(function(d) {
                box.classList.add('hidden');
                if (sport === 'football' && typeof d.possession === 'number') {
                    document.getElementById('fb-possession').value = d.possession;
                    document.getElementById('fb-possession-val').textContent = d.possession + '%';
                    document.getElementById('fb-shots').value = Math.round(d.shots_on_target);
                    document.getElementById('fb-shots-val').textContent = Math.round(d.shots_on_target);
                } else if (sport === 'nba' && typeof d.rebounds === 'number') {
                    document.getElementById('nba-rebounds').value = d.rebounds;
                    document.getElementById('nba-rebounds-val').textContent = d.rebounds;
                    document.getElementById('nba-assists').value = d.assists;
                    document.getElementById('nba-assists-val').textContent = d.assists;
                    document.getElementById('nba-shooting').value = d.shooting_percentage;
                    document.getElementById('nba-shooting-val').textContent = d.shooting_percentage + '%';
                }
            })
            .catch(function(e) { box.classList.add('hidden'); console.error('Stats error:', e); });
    }

    // ── Validation ──
    function validate() {
        var sport = sportInput.value, ok = false;
        if (sport === 'ipl') {
            var t1 = document.getElementById('ipl-team1').value;
            var t2 = document.getElementById('ipl-team2').value;
            var ts = document.getElementById('ipl-toss').value;
            ok = !!(t1 && t2 && ts && t1 !== t2);
        } else if (sport === 'football') {
            var h = document.getElementById('fb-home').value;
            var a = document.getElementById('fb-away').value;
            ok = !!(h && a && h !== a);
        } else {
            var h2 = document.getElementById('nba-home').value;
            var a2 = document.getElementById('nba-away').value;
            ok = !!(h2 && a2 && h2 !== a2);
        }
        submitBtn.disabled = !ok;
    }
    document.getElementById('ipl-toss').addEventListener('change', validate);

    // ── Submit ──
    form && form.addEventListener('submit', function(e) {
        e.preventDefault();
        var sport = sportInput.value;
        var payload = { sport: sport };
        if (sport === 'ipl') {
            payload.team1 = document.getElementById('ipl-team1').value;
            payload.team2 = document.getElementById('ipl-team2').value;
            payload.toss_winner = document.getElementById('ipl-toss').value;
            payload.toss_decision = document.getElementById('ipl-toss-decision').value;
            payload.venue = document.getElementById('ipl-venue').value;
        } else if (sport === 'football') {
            payload.home_team = document.getElementById('fb-home').value;
            payload.away_team = document.getElementById('fb-away').value;
            payload.possession = document.getElementById('fb-possession').value;
            payload.shots_on_target = document.getElementById('fb-shots').value;
        } else {
            payload.home_team = document.getElementById('nba-home').value;
            payload.away_team = document.getElementById('nba-away').value;
            payload.rebounds = document.getElementById('nba-rebounds').value;
            payload.assists = document.getElementById('nba-assists').value;
            payload.shooting_percentage = document.getElementById('nba-shooting').value;
        }

        placeholder.classList.add('hidden');
        resultCard.classList.remove('hidden');
        resultSpinner.classList.remove('hidden');
        resultContent.classList.add('hidden');

        fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        })
        .then(function(r) { return r.json(); })
        .then(function(d) {
            setTimeout(function() {
                resultSpinner.classList.add('hidden');
                resultContent.classList.remove('hidden');
                if (d.error) { alert(d.error); placeholder.classList.remove('hidden'); resultCard.classList.add('hidden'); return; }

                resultWinner.textContent = d.predicted_winner;
                resultProb.textContent = '0%';

                if (window.ArenaAnim) {
                    ArenaAnim.arcFill(probRing, d.win_probability, 900);
                    setTimeout(function() { ArenaAnim.countUp(resultProb, d.win_probability, 800, '%'); }, 100);
                    ArenaAnim.revealResult();
                } else {
                    resultProb.textContent = d.win_probability + '%';
                }

                var det = d.expected_details;
                scoreT1Name.textContent = abbr(d.team1);
                scoreT2Name.textContent = abbr(d.team2);
                scoreT1Val.textContent = det.team1_val;
                scoreT2Val.textContent = det.team2_val;
                scoreText.textContent = d.expected_score;
                scoreTitle.textContent = det.label;
                resultModel.textContent = d.model_name;
                resultAcc.textContent = d.model_accuracy + '%';

                histRows.innerHTML = '';
                if (d.history && d.history.length > 0) {
                    d.history.forEach(function(h) {
                        var tr = document.createElement('tr');
                        var td1 = document.createElement('td'); td1.textContent = h.team1 + ' vs ' + h.team2;
                        var td2 = document.createElement('td');
                        if (h.winner === 'Draw') { td2.textContent = 'Draw'; }
                        else {
                            var winnerSpan = document.createElement('span');
                            winnerSpan.className = 'hist-winner';
                            winnerSpan.textContent = h.winner + ' won';
                            td2.appendChild(winnerSpan);
                        }
                        var td3 = document.createElement('td'); td3.textContent = h.score || (h.team1_runs + '-' + h.team2_runs);
                        tr.appendChild(td1); tr.appendChild(td2); tr.appendChild(td3);
                        histRows.appendChild(tr);
                    });
                    if (window.ArenaAnim) {
                        setTimeout(function() { ArenaAnim.staggerIn('#result-history-rows tr', 60, 0); }, 200);
                    }
                } else {
                    var tr2 = document.createElement('tr');
                    tr2.innerHTML = '<td colspan="3" style="text-align:center;color:var(--text-muted);padding:16px 0">No historical matches found.</td>';
                    histRows.appendChild(tr2);
                }
            }, 500);
        })
        .catch(function(e) {
            resultSpinner.classList.add('hidden');
            console.error('Prediction error:', e);
            alert('Prediction failed. Check server log.');
            placeholder.classList.remove('hidden');
            resultCard.classList.add('hidden');
        });
    });

    function abbr(name) {
        if (!name) return '';
        var parts = name.split(' ');
        if (parts.length >= 2) return parts.map(function(p) { return p[0]; }).join('').toUpperCase();
        return name.substring(0, 3).toUpperCase();
    }

    // FAQ Accordion
    document.querySelectorAll('.faq-question').forEach(function(q) {
        q.addEventListener('click', function() {
            var item = q.closest('.faq-item');
            var open = item.classList.contains('open');
            document.querySelectorAll('.faq-item.open').forEach(function(o) { if (o !== item) o.classList.remove('open'); });
            item.classList.toggle('open');
            q.setAttribute('aria-expanded', !open);
        });
    });
});
