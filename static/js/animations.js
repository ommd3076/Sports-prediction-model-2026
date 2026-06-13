const ArenaAnim = (function() {
    'use strict';

    function reducedMotion() {
        return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }

    function countUp(el, target, duration, suffix) {
        if (!el || !window.anime) return;
        suffix = suffix || '';
        duration = duration || 800;
        if (reducedMotion()) { el.textContent = target + suffix; return; }
        var o = { v: 0 };
        anime({
            targets: o, v: target,
            duration: duration,
            easing: 'cubicBezier(0.4, 0, 0.2, 1)',
            round: true,
            update: function() { el.textContent = o.v + suffix; }
        });
    }

    function arcFill(circle, percent, duration) {
        if (!circle || !window.anime) return;
        duration = duration || 800;
        var r = parseFloat(circle.getAttribute('r'));
        var circ = 2 * Math.PI * r;
        var offset = circ - (percent / 100) * circ;
        if (reducedMotion()) { circle.style.strokeDashoffset = offset; return; }
        anime({
            targets: circle,
            strokeDashoffset: [circ, offset],
            duration: duration,
            easing: 'cubicBezier(0.4, 0, 0.2, 1)'
        });
    }

    function staggerIn(selector, stagger, delay) {
        if (!window.anime) return;
        stagger = stagger || 80;
        delay = delay || 0;
        if (reducedMotion()) {
            document.querySelectorAll(selector).forEach(function(el) {
                el.style.opacity = '1';
                el.style.transform = 'none';
            });
            return;
        }
        anime({
            targets: selector,
            opacity: [0, 1],
            translateY: [16, 0],
            duration: 500,
            delay: anime.stagger(stagger, { start: delay }),
            easing: 'cubicBezier(0.4, 0, 0.2, 1)'
        });
    }

    function shake(el) {
        if (!el || !window.anime || reducedMotion()) return;
        anime({
            targets: el,
            translateX: [0, -6, 6, -4, 4, 0],
            duration: 400,
            easing: 'easeInOutSine'
        });
    }

    function revealResult() {
        if (!window.anime || reducedMotion()) return;
        var tl = anime.timeline({ easing: 'cubicBezier(0.4, 0, 0.2, 1)' });

        tl.add({ targets: '.result-badge', scale: [0, 1], opacity: [0, 1], duration: 400, easing: 'cubicBezier(0.34, 1.56, 0.64, 1)' }, 0);
        tl.add({ targets: '.winner-trophy', translateY: [-20, 0], opacity: [0, 1], duration: 500 }, 200);
        tl.add({ targets: '#result-winner-team', opacity: [0, 1], translateY: [10, 0], duration: 400 }, 400);
        tl.add({ targets: '.probability-container', opacity: [0, 1], scale: [0.9, 1], duration: 500 }, 500);
        tl.add({ targets: '.score-display-box', opacity: [0, 1], translateY: [12, 0], duration: 400 }, 800);
        tl.add({ targets: '.model-info-box', opacity: [0, 1], translateY: [8, 0], duration: 300 }, 1000);
        tl.add({ targets: '.history-box', opacity: [0, 1], translateY: [8, 0], duration: 300 }, 1100);
    }

    return { countUp: countUp, arcFill: arcFill, staggerIn: staggerIn, shake: shake, revealResult: revealResult };
})();
