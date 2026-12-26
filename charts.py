"""Drawing code only. There is no RL in this file."""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from blackjack import ALL_MOVES, BASIC_MOVES, DOUBLE, HIT, STAND

INK, SOFT_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MOVES = {HIT: ("H", BLUE, "hit"), STAND: ("S", ORANGE, "stand"), DOUBLE: ("D", AQUA, "double")}

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
plt.rcParams["text.color"] = INK


def style_hands_axes(ax):
    ax.set_xlabel("Hands trained (each gridline is 10 times more)", color=SOFT_INK)
    ax.set_ylabel("Average reward per hand", color=SOFT_INK)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.minorticks_off()
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT_INK, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def reference_line(ax, name, value, right_edge):
    ax.axhline(value, color=SOFT_INK, linewidth=1.5, dashes=(6, 4), zorder=1)
    ax.annotate(f"{name} {value:.3f}", (right_edge, value), xytext=(8, 0),
                textcoords="offset points", va="center", color=SOFT_INK)


def learning_curve(points, baselines, path):
    """points: list of (hands trained, average reward)."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    hands, rewards = zip(*points)
    right_edge = hands[-1] * 1.4

    ax.set_xscale("log")
    ax.set_xlim(hands[0] * 0.8, right_edge)
    ax.set_ylim(min(*rewards, *baselines.values()) - 0.05, 0)
    for name, value in baselines.items():
        reference_line(ax, name, value, right_edge)

    ax.plot(hands, rewards, color=BLUE, linewidth=2, zorder=3)
    ax.plot(hands[-1], rewards[-1], "o", color=BLUE, markersize=9,
            markeredgecolor="white", markeredgewidth=2, zorder=4)
    ax.annotate(f"Agent {rewards[-1]:.3f}", (hands[-1], rewards[-1]), xytext=(0, 9),
                textcoords="offset points", ha="right", weight="bold")

    ax.set_title("The agent improves as it plays more hands",
                 loc="left", fontsize=14, weight="bold", pad=14)
    style_hands_axes(ax)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def comparison(hands, curves, best, title, path):
    """curves: {agent name: one list of rewards per run}."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    right_edge = hands[-1] * 1.2
    ax.set_xscale("log")
    ax.set_xlim(hands[0] * 0.9, right_edge)
    lowest = min(min(run) for runs in curves.values() for run in runs)
    ax.set_ylim(min(-0.2, lowest - 0.01), 0)
    reference_line(ax, "Best possible", best, right_edge)

    for color, (name, runs) in zip((BLUE, ORANGE), curves.items()):
        columns = list(zip(*runs))
        ax.fill_between(hands, [min(c) for c in columns], [max(c) for c in columns],
                        color=color, alpha=0.12, linewidth=0, zorder=2)
        ax.plot(hands, [sum(c) / len(c) for c in columns], "o-", color=color, linewidth=2,
                markersize=8, markeredgecolor="white", markeredgewidth=2, label=name, zorder=3)

    ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=14)
    ax.legend(loc="lower right", frameon=False, title="Line: average of all runs\n"
              "Shading: worst to best run", alignment="left")
    style_hands_axes(ax)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def strategy(policy, path, can_double=False):
    """Draw the learned first move. Without doubling, below 12 is always a hit."""
    moves = ALL_MOVES if can_double else BASIC_MOVES
    dealer_cards = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]
    lowest = 4 if can_double else 12
    rows = 22 - lowest
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.6 + 0.4 * rows), dpi=150)

    for ax, usable_ace, title in ((axes[0], False, "No usable ace"),
                                  (axes[1], True, "With a usable ace")):
        totals = list(range(21, 11 if usable_ace else lowest - 1, -1))
        for row, total in enumerate(totals):
            for column, card in enumerate(dealer_cards):
                letter, color, _ = MOVES[policy((total, card, usable_ace), moves)]
                ax.add_patch(Rectangle((column + 0.03, row + 0.03), 0.94, 0.94,
                                       color=color, linewidth=0))
                ax.text(column + 0.5, row + 0.52, letter, color="white",
                        ha="center", va="center", weight="bold")
        ax.set_xlim(0, len(dealer_cards))
        ax.set_ylim(rows, 0)
        ax.set_xticks([c + 0.5 for c in range(len(dealer_cards))],
                      ["A" if card == 1 else card for card in dealer_cards])
        ax.set_yticks([r + 0.5 for r in range(len(totals))], totals)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Dealer's visible card", color=SOFT_INK)
        ax.set_ylabel("My total", color=SOFT_INK)
        ax.tick_params(colors=SOFT_INK, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    if can_double:
        axes[1].text(0, 11, "Doubling is only allowed on the first move.\n"
                     "After that, the choice is hit or stand.", color=SOFT_INK, va="top")
    fig.suptitle("What the agent learned to do", x=0.065, y=0.99, ha="left",
                 fontsize=15, weight="bold")
    fig.legend(handles=[Patch(color=MOVES[move][1], label=f"{MOVES[move][0]} = {MOVES[move][2]}")
                        for move in MOVES if move in moves],
               loc="upper right", bbox_to_anchor=(0.985, 1.0), ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=3)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
