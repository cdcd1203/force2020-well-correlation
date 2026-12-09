"""共用常數與小工具（配色、地層排序）。"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

GROUP_COLORS = {
    'NORDLAND GP.': '#fdd49e', 'HORDALAND GP.': '#fdbb84', 'ROGALAND GP.': '#fc8d59',
    'SHETLAND GP.': '#9ecae1', 'CROMER KNOLL GP.': '#a1d99b', 'VIKING GP.': '#636363',
    'VESTLAND GP.': '#ffe34d', 'DUNLIN GP.': '#c994c7', 'BOKNFJORD GP.': '#bcbddc',
    'HEGRE GP.': '#e7298a', 'ZECHSTEIN GP.': '#f781bf', 'ROTLIEGENDES GP.': '#d95f0e',
    'BAAT GP.': '#fec44f', 'TYNE GP.': '#8c6bb1'}

LITH = {30000: ('Sandstone', '#ffff00'), 65030: ('Sandstone/Shale', '#f2c80f'),
        65000: ('Shale', '#8c8c8c'), 80000: ('Marl', '#7cc576'), 74000: ('Dolomite', '#bf5bff'),
        70000: ('Limestone', '#3ca0ff'), 70032: ('Chalk', '#c5e5ff'), 88000: ('Halite', '#ff9ec4'),
        86000: ('Anhydrite', '#ff7f50'), 99000: ('Tuff', '#8b4513'), 90000: ('Coal', '#000000'),
        93000: ('Basement', '#fc0000')}

LITH_COL = 'FORCE_2020_LITHOFACIES_LITHOLOGY'


def unit_color(u):
    return GROUP_COLORS.get(u, plt.cm.tab20(sum(map(ord, str(u))) % 20))


def darken(c, f=0.6):
    return tuple(np.array(mcolors.to_rgb(c)) * f)


def order_units(picks):
    """picks = {井名: {單元: 深度}} → 依平均深度排序的單元清單"""
    units = {u for p in picks.values() for u in p}
    return sorted(units, key=lambda u: np.mean([p[u] for p in picks.values() if u in p]))


def fill_units(ax, w, d, col, x0=0.0, x1=1.0, alpha=1.0):
    """在軌道上依地層單元填色"""
    for u in w[col].dropna().unique():
        ax.fill_betweenx(d, x0, x1, where=(w[col] == u).values, color=unit_color(u), alpha=alpha, lw=0)
