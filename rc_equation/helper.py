"""Plot helpers for rc_equation.qmd.

All take the RC run: time t (ms), V(t) (mV), injected current I(t) (nA), E_L (mV), tau (ms),
membrane resistance R_m (MOhm), so R_m * I is in mV.

simulate_cell(t, V, I, E_L, tau, R_m)        ion positions per frame for the membrane-charging picture
animate_cell(t, V, I, E_L, tau, R_m)         interactive plotly animation (+ V(t) and I(t)) for the page
save_gif(path, t, V, I, E_L, tau, R_m)       the same animation as a looping GIF

Run `python helper.py` to regenerate media/rc_pulse.gif.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

L = 1.6        # half-width of the drawing box, in units of the cell radius
R = 1.0        # cell radius
TIP = np.array([-0.35, 0.35])                # electrode tip
CH_ANG = np.deg2rad([20, 110, 200, 290])     # leak channel angles


def simulate_cell(t, V, I, E_L, tau, R_m, every=10, dots_per_mV=1.0, bulk_density=20, step=0.04):
    """Return [(k, bulk_xy, excess_xy, excess_visible)] with one entry per frame (every `every` steps)."""
    # grey dots: bulk ions, constant count, diffusing on their own side of the membrane.
    # red dots:  excess positive charge. Injected at the electrode tip, collect on the inner face
    #            of the membrane, leave through the channels. Red count = dots_per_mV * (V - E_L).
    rng = np.random.default_rng(0)
    RI = R_m * np.asarray(I)                     # mV
    dt = t[1] - t[0]
    dt_f = every * dt

    # --- bulk ions ---
    def scatter_points(n, inside):
        if inside:
            r, th = 0.9 * R * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2*np.pi, n)
            return np.c_[r*np.cos(th), r*np.sin(th)]
        xy = rng.uniform(-L, L, (4*n, 2))
        return xy[np.hypot(*xy.T) > R + 0.05][:n]
    n_bulk_in = int(bulk_density * np.pi * R**2)
    n_bulk_out = int(bulk_density * ((2*L)**2 - np.pi * R**2))
    bulk = np.vstack([scatter_points(n_bulk_in, True), scatter_points(n_bulk_out, False)])
    bulk_in = np.arange(len(bulk)) < n_bulk_in

    # --- excess charge: states 0 parked (hidden at tip), 1 travelling, 2 on membrane, 3 leaving, 4 gone ---
    tip, ch_ang = TIP, CH_ANG
    M = int(dots_per_mV * np.clip(RI, 0, None).sum() * dt / tau) + 20
    pos = np.tile(tip, (M, 1)).astype(float)
    state = np.zeros(M, int)
    goal = np.zeros((M, 2))
    inj_acc = 0.0
    snaps = []

    def polar(ang, rad):
        return np.c_[rad*np.cos(ang), rad*np.sin(ang)]

    for k in range(0, len(t), every):
        # bulk: diffuse, bounce off walls and membrane
        bulk += rng.normal(0, step, bulk.shape)
        bulk[:] = np.where(np.abs(bulk) > L, np.sign(bulk) * (2*L - np.abs(bulk)), bulk)
        rad = np.hypot(*bulk.T)
        fix = bulk_in & (rad > 0.9*R)
        bulk[fix] *= ((1.8*R - rad[fix]) / rad[fix])[:, None]
        fix = ~bulk_in & (rad < R + 0.05)
        bulk[fix] *= ((2*R + 0.1 - rad[fix]) / rad[fix])[:, None]

        # advance excess charges one stage
        state[state == 4] = 0; pos[state == 0] = tip
        out = state == 3; pos[out] *= ((R + 0.3) / np.hypot(*pos[out].T))[:, None]; state[out] = 4
        arr = state == 1; pos[arr] = goal[arr]; state[arr] = 2
        on = np.where(state == 2)[0]
        if len(on):                               # jiggle along the membrane
            ang = np.arctan2(pos[on, 1], pos[on, 0]) + rng.normal(0, 0.05, len(on))
            pos[on] = polar(ang, R - 0.07 + rng.normal(0, 0.015, len(on)))

        # inject: RI(t) dt / tau (in mV) worth of charge per frame
        inj_acc += dots_per_mV * RI[max(k - every, 0):k].sum() * dt / tau
        parked = np.where(state == 0)[0][:int(inj_acc)]
        inj_acc -= len(parked)
        goal[parked] = polar(rng.uniform(0, 2*np.pi, len(parked)), R - 0.07)
        pos[parked] = (tip + goal[parked]) / 2
        state[parked] = 1

        # leak: send out whatever exceeds the target charge Q = dots_per_mV * (V - E_L)
        target = int(round(dots_per_mV * (V[k] - E_L)))
        extra = np.isin(state, [1, 2]).sum() - target
        on = np.where(state == 2)[0]
        if extra > 0 and len(on):
            ang = np.arctan2(pos[on, 1], pos[on, 0])
            d = np.abs(np.angle(np.exp(1j * (ang[:, None] - ch_ang[None, :]))))  # angle to each channel
            leave = on[np.argsort(d.min(1))][:extra]
            nearest = ch_ang[d[np.argsort(d.min(1))][:extra].argmin(1)]
            pos[leave] = polar(nearest, R)
            state[leave] = 3

        snaps.append((k, bulk.copy(), pos.copy(), np.isin(state, [1, 2, 3]).astype(float)))
    return snaps


def _I_range(I):
    top = max(np.max(I), 0); bot = min(np.min(I), 0)
    span = (top - bot) or 1.0
    return bot - 0.05 * span, top + 0.05 * span


def animate_cell(t, V, I, E_L, tau, R_m, every=10, **sim):
    """Interactive plotly animation for the page; `sim` is passed to simulate_cell."""
    from IPython.display import HTML
    snaps = simulate_cell(t, V, I, E_L, tau, R_m, every=every, **sim)
    tip, ch_ang = TIP, CH_ANG

    def bulk_trace(xy):
        return go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers",
                          marker=dict(size=4, color="gray", opacity=0.45))
    def excess_trace(xy, vis):
        return go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers",
                          marker=dict(size=6, color="crimson", opacity=vis))

    ring = np.linspace(0, 2*np.pi, 200)
    chx, chy = [], []
    for a in ch_ang:                               # channels: short bars across the membrane
        chx += [(R - 0.08)*np.cos(a), (R + 0.08)*np.cos(a), None]
        chy += [(R - 0.08)*np.sin(a), (R + 0.08)*np.sin(a), None]

    fig = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55], horizontal_spacing=0.2,
                        specs=[[{}, {"secondary_y": True}]])
    fig.add_trace(bulk_trace(snaps[0][1]), 1, 1)                                             # 0
    fig.add_trace(excess_trace(snaps[0][2], snaps[0][3]), 1, 1)                              # 1
    fig.add_trace(go.Scatter(x=R*np.cos(ring), y=R*np.sin(ring), mode="lines",
                             line=dict(color="black", width=3)), 1, 1)                       # 2 membrane
    fig.add_trace(go.Scatter(x=chx, y=chy, mode="lines",
                             line=dict(color="seagreen", width=9)), 1, 1)                    # 3 channels
    fig.add_trace(go.Scatter(x=[-1.55, tip[0]], y=[1.55, tip[1]], mode="lines",
                             line=dict(color="royalblue", width=4)), 1, 1)                   # 4 electrode
    fig.add_trace(go.Scatter(x=t, y=V, mode="lines", line=dict(color="black")), 1, 2)        # 5
    fig.add_trace(go.Scatter(x=[t[0]], y=[V[0]], mode="markers",
                             marker=dict(size=10, color="crimson")), 1, 2)                   # 6
    fig.add_trace(go.Scatter(x=t, y=I, mode="lines", fill="tozeroy", fillcolor="rgba(255,165,0,0.15)",
                             line=dict(color="darkorange", width=1.5)),
                  row=1, col=2, secondary_y=True)                                            # 7 I(t)

    # I(t) (trace 7) is resent unchanged in every frame: plotly drops traces on an overlaid
    # axis (yaxis3) during redraw-free animation unless they are part of the frame.
    fig.frames = [go.Frame(name=f"{t[k]:.0f}", traces=[0, 1, 6, 7],
                           data=[bulk_trace(b), excess_trace(xy, vis), go.Scatter(x=[t[k]], y=[V[k]]),
                                 go.Scatter(x=t, y=I)])
                  for k, b, xy, vis in snaps]

    play = dict(frame=dict(duration=80, redraw=False), fromcurrent=True,
                transition=dict(duration=80, easing="linear"))
    fig.update_layout(
        height=470, margin=dict(l=0, r=0, t=40, b=0), showlegend=False, hovermode=False,
        xaxis=dict(visible=False, range=[-L, L]),
        yaxis=dict(visible=False, range=[-L, L], scaleanchor="x"),
        xaxis2_title="t (ms)", yaxis2_title="V (mV)",
        yaxis3=dict(title=dict(text="I (nA)", font=dict(color="darkorange")), range=_I_range(I),
                    tickfont=dict(color="darkorange"), showgrid=False),
        annotations=list(fig.layout.annotations) + [
            dict(x=-1.5, y=1.5, xref="x", yref="y", text="electrode", showarrow=False,
                 xanchor="left", yanchor="bottom", font=dict(color="royalblue")),
            dict(x=(R + 0.12)*np.cos(ch_ang[0]), y=(R + 0.12)*np.sin(ch_ang[0]), xref="x", yref="y",
                 text="leak channel", showarrow=False, xanchor="left", font=dict(color="seagreen"))],
        updatemenus=[dict(type="buttons", x=0, y=0, buttons=[
            dict(label="Play", method="animate", args=[None, play]),
            dict(label="Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
        sliders=[dict(currentvalue=dict(prefix="t = ", suffix=" ms"), steps=[
            dict(label=f.name, method="animate",
                 args=[[f.name], dict(frame=dict(duration=0, redraw=False), mode="immediate")])
            for f in fig.frames])],
    )

    # quarto-live's built-in plotly renderer drops fig.frames, so draw the figure ourselves
    return HTML(f"""<div></div>
<script>
(async (el) => {{
  if (!window.Plotly) await new Promise((ok, err) => {{
    const s = document.createElement("script");
    s.src = "https://cdn.plot.ly/plotly-2.35.2.min.js"; s.onload = ok; s.onerror = err;
    document.head.appendChild(s);
  }});
  const fig = {fig.to_json()};
  await Plotly.newPlot(el, fig.data, fig.layout);
  Plotly.addFrames(el, fig.frames);
}})(document.currentScript.previousElementSibling);
</script>""")


def save_gif(path, t, V, I, E_L, tau, R_m, every=10, fps=12, dpi=90, **sim):
    """Draw the same animation with matplotlib and save it as a GIF that loops forever."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    snaps = simulate_cell(t, V, I, E_L, tau, R_m, every=every, **sim)
    fig, (ax, axV) = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw=dict(width_ratios=[1, 1.3]))

    ring = np.linspace(0, 2*np.pi, 200)
    ax.plot(R*np.cos(ring), R*np.sin(ring), color="black", lw=2.5)
    for a in CH_ANG:
        ax.plot([(R - 0.08)*np.cos(a), (R + 0.08)*np.cos(a)],
                [(R - 0.08)*np.sin(a), (R + 0.08)*np.sin(a)], color="seagreen", lw=6, solid_capstyle="butt")
    ax.plot([-1.55, TIP[0]], [1.55, TIP[1]], color="royalblue", lw=3)
    ax.text(-1.5, 1.45, "electrode", color="royalblue", va="top", fontsize=9)
    ax.text((R + 0.12)*np.cos(CH_ANG[0]), (R + 0.12)*np.sin(CH_ANG[0]), "leak channel",
            color="seagreen", fontsize=9, va="center")
    bulk = ax.scatter([], [], s=6, color="gray", alpha=0.45)
    excess = ax.scatter([], [], s=16, color="crimson")
    ax.set(xlim=(-L, L), ylim=(-L, L), aspect="equal"); ax.axis("off")

    axI = axV.twinx()
    axI.fill_between(t, I, color="orange", alpha=0.15, lw=0)
    axI.plot(t, I, color="darkorange", lw=1.2)
    axI.set_ylim(*_I_range(I)); axI.set_ylabel("I (nA)", color="darkorange")
    axI.tick_params(axis="y", colors="darkorange")
    axV.set_zorder(axI.get_zorder() + 1); axV.patch.set_visible(False)   # V on top of I
    axV.plot(t, V, color="black", lw=1.5)
    dot, = axV.plot([], [], "o", color="crimson", ms=8)
    axV.set(xlabel="t (ms)", ylabel="V (mV)", xlim=(t[0], t[-1]))
    title = axV.set_title(f"t = {t[0]:.0f} ms")
    fig.tight_layout()

    def draw(i):
        k, b, xy, vis = snaps[i]
        bulk.set_offsets(b)
        excess.set_offsets(xy[vis > 0] if vis.any() else np.empty((0, 2)))
        dot.set_data([t[k]], [V[k]])
        title.set_text(f"t = {t[k]:.0f} ms")
        return bulk, excess, dot, title

    FuncAnimation(fig, draw, frames=len(snaps)).save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    # same square-wave RC run as the page; regenerates the GIF shown at the top of rc_equation.qmd
    import os
    tau, E_L, R_m, I0 = 10.0, -70.0, 10.0, 4.0
    t_on, t_off, T, dt = 10.0, 40.0, 80.0, 0.1
    t = np.arange(0, T + dt, dt)
    I = np.where((t >= t_on) & (t < t_off), I0, 0.0)
    V = np.empty_like(t); V[0] = E_L
    for k in range(len(t) - 1):
        V[k+1] = V[k] + dt / tau * (-(V[k] - E_L) + R_m * I[k])

    # self-check: red charge on the membrane tracks V - E_L (1 dot per mV, ±1)
    for k, _, xy, vis in simulate_cell(t, V, I, E_L, tau, R_m):
        inside = ((vis > 0) & (np.hypot(*xy.T) < R)).sum()
        assert abs(inside - round(V[k] - E_L)) <= 1, (t[k], inside, V[k] - E_L)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media", "rc_pulse.gif")
    save_gif(out, t, V, I, E_L, tau, R_m)
    print("wrote", out)
