// Função de render do BalancerEnv para a ExTrack UI do RLtools (e para o https://studio.rl.tools).
//
// Contrato (rl-tools/static/extrack_ui/TrajectoryPlayer.js):
//   init(canvas, options)                      -> ui_state
//   episode_init(ui_state, parameters)         (opcional, no começo de cada episódio)
//   render(ui_state, parameters, state, action)
//
// state:      {t, x, x_dot, theta, theta_dot, psi, psi_dot, theta_hat, force, v_motor}   (SI; θ positivo = inclinado para a frente)
// parameters: {r, l, body_height, v_bat, action_delay, ...}             (gravados por balancer_s2/extrack.py)
// action:     [a_L, a_R], duty normalizado em [-1, 1] por roda (a vista lateral mostra a média)

const VIEW_WIDTH_M = 0.7;          // largura do mundo visível (m)

export async function init(canvas, options) {
    return {
        ctx: canvas.getContext('2d'),
        dpr: (options && options.devicePixelRatio) || 1,
        last_t: -1,
        trail: [],
    };
}

export async function episode_init(ui_state, parameters) {
    ui_state.last_t = -1;
    ui_state.trail = [];
}

function palette() {
    const dark = typeof window !== 'undefined' && window.matchMedia &&
        window.matchMedia('(prefers-color-scheme: dark)').matches;
    return dark ? {
        bg: '#15181d', ground: '#59606b', tick: '#3a4049', text: '#e6e8eb', muted: '#9aa3ad',
        body: '#4c8bf5', cg: '#ffd166', wheel: '#c9ced6', hub: '#15181d', est: '#ff9f43',
        pwmPos: '#2ec27e', pwmNeg: '#e66100', force: '#f66151', fall: 'rgba(224,27,36,0.22)',
    } : {
        bg: '#ffffff', ground: '#4a4f57', tick: '#c4c9d0', text: '#1d2127', muted: '#5f6772',
        body: '#2864d8', cg: '#d99a00', wheel: '#30353c', hub: '#ffffff', est: '#e66100',
        pwmPos: '#1f9d5a', pwmNeg: '#c64600', force: '#d0312d', fall: 'rgba(224,27,36,0.14)',
    };
}

function arrow(ctx, x0, y0, x1, y1, color, width) {
    const ang = Math.atan2(y1 - y0, x1 - x0);
    const head = 4 * width;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - head * Math.cos(ang - 0.45), y1 - head * Math.sin(ang - 0.45));
    ctx.lineTo(x1 - head * Math.cos(ang + 0.45), y1 - head * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
}

export async function render(ui_state, parameters, state, action) {
    const ctx = ui_state.ctx;
    const W = ctx.canvas.width;
    const H = ctx.canvas.height;
    const c = palette();
    const p = parameters || {};
    const r = p.r || 0.0335;
    const l = p.l || 0.055;
    const bodyH = p.body_height || 0.15;
    const bodyW = 0.08;

    const x = state.x || 0;
    const theta = state.theta || 0;
    const thetaHat = (state.theta_hat === undefined) ? null : state.theta_hat;
    const force = state.force || 0;
    const a = (action && action.length) ? Math.max(-1, Math.min(1, action.reduce((u, v) => u + v, 0) / action.length)) : 0;
    const t = state.t || 0;
    if (t < ui_state.last_t) ui_state.trail = [];   // episódio novo (o player pode não chamar episode_init)
    ui_state.last_t = t;

    // escala: VIEW_WIDTH_M cabe na largura; câmera segue o robô na horizontal
    const s = W / VIEW_WIDTH_M;
    const groundY = H * 0.78;
    const camX = x;
    const toPx = (wx) => W / 2 + (wx - camX) * s;

    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, W, H);
    const fallen = state.fallen ?? false;  // queda = voltou à haste (env.py)
    if (fallen) {
        ctx.fillStyle = c.fall;
        ctx.fillRect(0, 0, W, H);
    }

    // chão, marcas de 10 cm e origem
    const fs = Math.max(10, Math.round(H * 0.035));
    ctx.font = `${fs}px sans-serif`;
    ctx.textAlign = 'center';
    const first = Math.floor((camX - VIEW_WIDTH_M) * 10) / 10;
    for (let m = first; m <= camX + VIEW_WIDTH_M; m += 0.1) {
        const px = toPx(m);
        const isOrigin = Math.abs(m) < 1e-6;
        ctx.strokeStyle = isOrigin ? c.ground : c.tick;
        ctx.lineWidth = isOrigin ? 2 : 1;
        ctx.beginPath();
        ctx.moveTo(px, groundY);
        ctx.lineTo(px, groundY + (isOrigin ? 14 : 8));
        ctx.stroke();
        if (Math.abs((m * 10) % 5) < 1e-6 || isOrigin) {
            ctx.fillStyle = c.muted;
            ctx.fillText(`${(isOrigin ? 0 : m).toFixed(1)} m`, px, groundY + 14 + fs);
        }
    }
    ctx.strokeStyle = c.ground;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, groundY);
    ctx.lineTo(W, groundY);
    ctx.stroke();

    // rastro do eixo (últimos ~2 s)
    ui_state.trail.push(x);
    if (ui_state.trail.length > 400) ui_state.trail.shift();
    ctx.strokeStyle = c.tick;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ui_state.trail.forEach((tx, i) => {
        const px = toPx(tx);
        const py = groundY - 3;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    const ax = toPx(x);
    const ay = groundY - r * s;

    // corpo: retângulo do eixo até bodyH, girado por θ (θ > 0 tomba para +x, à direita)
    ctx.save();
    ctx.translate(ax, ay);
    ctx.rotate(theta);
    ctx.fillStyle = c.body;
    ctx.globalAlpha = 0.9;
    ctx.fillRect(-bodyW / 2 * s, -bodyH * s, bodyW * s, bodyH * s);
    ctx.globalAlpha = 1;
    // CG
    ctx.fillStyle = c.cg;
    ctx.beginPath();
    ctx.arc(0, -l * s, Math.max(3, 0.008 * s), 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();

    // θ̂ do Kalman: linha tracejada
    if (thetaHat !== null) {
        ctx.save();
        ctx.translate(ax, ay);
        ctx.rotate(thetaHat);
        ctx.setLineDash([6, 5]);
        ctx.strokeStyle = c.est;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(0, -(bodyH + 0.03) * s);
        ctx.stroke();
        ctx.restore();
    }

    // roda: gira com o rolamento φ = x/r
    const phi = x / r;
    ctx.fillStyle = c.wheel;
    ctx.beginPath();
    ctx.arc(ax, ay, r * s, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = c.hub;
    ctx.lineWidth = 2;
    for (let k = 0; k < 3; k++) {
        const ang = phi + k * 2 * Math.PI / 3;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax + 0.8 * r * s * Math.cos(ang), ay + 0.8 * r * s * Math.sin(ang));
        ctx.stroke();
    }

    // força externa no CG
    if (Math.abs(force) > 0.2) {
        const cgx = ax + l * s * Math.sin(theta);
        const cgy = ay - l * s * Math.cos(theta);
        const len = Math.min(0.25, 0.08 * Math.abs(force)) * s * Math.sign(force);
        arrow(ctx, cgx - len, cgy, cgx, cgy, c.force, 3);
    }

    // barra de PWM
    const barW = W * 0.35, barH = Math.max(8, H * 0.025);
    const bx = W - barW / 2 - 16, by = 16 + fs + 6;
    ctx.strokeStyle = c.muted;
    ctx.lineWidth = 1;
    ctx.strokeRect(bx - barW / 2, by, barW, barH);
    ctx.fillStyle = a >= 0 ? c.pwmPos : c.pwmNeg;
    ctx.fillRect(a >= 0 ? bx : bx + a * barW / 2, by, Math.abs(a) * barW / 2, barH);
    ctx.beginPath();
    ctx.moveTo(bx, by - 3);
    ctx.lineTo(bx, by + barH + 3);
    ctx.stroke();
    ctx.fillStyle = c.text;
    ctx.textAlign = 'center';
    ctx.fillText((action && action.length === 2) ? `PWM L ${action[0].toFixed(2)}  R ${action[1].toFixed(2)}` : `PWM a = ${a.toFixed(2)}`, bx, by - 6);

    // texto
    const deg = (v) => (v * 180 / Math.PI).toFixed(1);
    ctx.textAlign = 'left';
    ctx.fillStyle = c.text;
    const lines = [
        `t = ${t.toFixed(2)} s`,
        `θ = ${deg(theta)}°` + (thetaHat !== null ? `   θ̂ = ${deg(thetaHat)}°` : ''),
        `x = ${x.toFixed(3)} m   ẋ = ${(state.x_dot || 0).toFixed(2)} m/s`,
        `ψ = ${deg(state.psi || 0)}°   ψ̇ = ${(state.psi_dot || 0).toFixed(2)} rad/s`,
    ];
    lines.forEach((t, i) => ctx.fillText(t, 16, 16 + fs * (i + 1) * 1.25));
    if (fallen) {
        ctx.fillStyle = c.force;
        ctx.font = `bold ${Math.round(fs * 1.3)}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.fillText('QUEDA (voltou à haste)', W / 2, H * 0.2);
    }
}
