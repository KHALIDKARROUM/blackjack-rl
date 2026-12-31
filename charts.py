"""Drawing code only. There is no RL in this file."""
from statistics import median

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from blackjack import ALL_MOVES, BASIC_MOVES, DOUBLE, HIT, STAND

INK, SOFT_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
# Letter, color, color of the letter, and name of each move. The same colors as in web/style.css.
MOVES = {HIT: ("H", "#1f63b5", "white", "hit"), STAND: ("S", "#b3243b", "white", "stand"),
         DOUBLE: ("D", "#a87613", "#1d1404", "double")}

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


def draw_runs(ax, hands, curves):
    """One line per agent, with shading from its worst to its best run."""
    for color, (name, runs) in zip((BLUE, ORANGE), curves.items()):
        columns = list(zip(*runs))
        ax.fill_between(hands, [min(c) for c in columns], [max(c) for c in columns],
                        color=color, alpha=0.12, linewidth=0, zorder=2)
        ax.plot(hands, [sum(c) / len(c) for c in columns], "o-", color=color, linewidth=2,
                markersize=8, markeredgecolor="white", markeredgewidth=2, label=name, zorder=3)


def comparison(hands, curves, best, title, path):
    """curves: {agent name: one list of rewards per run}."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    right_edge = hands[-1] * 1.2
    ax.set_xscale("log")
    ax.set_xlim(hands[0] * 0.9, right_edge)
    lowest = min(min(run) for runs in curves.values() for run in runs)
    ax.set_ylim(min(-0.2, lowest - 0.01), 0)
    reference_line(ax, "Best possible", best, right_edge)
    draw_runs(ax, hands, curves)

    ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=14)
    ax.legend(loc="lower right", frameon=False, title="Line: average of all runs\n"
              "Shading: worst to best run", alignment="left")
    style_hands_axes(ax)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def counting(hands, curves, book, values, bets, path):
    """Left: learning with and without the count. Right: the next hand's value for each count."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    left.set_xscale("log")
    left.set_xlim(hands[0] * 0.8, hands[-1] * 1.3)
    left.axhline(book, color=SOFT_INK, linewidth=1.5, dashes=(6, 4), zorder=1,
                 label="Book strategy, without counting")
    draw_runs(left, hands, curves)
    left.set_title("Counting needs more practice, then plays better",
                   loc="left", fontsize=14, weight="bold", pad=14)
    left.legend(loc="lower right", frameon=False)
    style_hands_axes(left)
    left.set_ylabel("Average result per hand, always betting 1", color=SOFT_INK)

    top = len(values) // 2
    counts = [f"{level - top:+d}".replace("-", "\u2212") if level != top else "0"
              for level in range(len(values))]
    counts[0], counts[-1] = f"{counts[0]}\nor less", f"{counts[-1]}\nor more"
    colors = [BLUE if bet > 1 else AXIS for bet in bets]
    right.bar(counts, values, width=0.8, color=colors, zorder=2)
    right.axhline(0, color=SOFT_INK, linewidth=1)
    right.margins(y=0.12)
    for x, value in enumerate(values):
        text, side = f"{value:+.3f}".replace("-", "\u2212"), 1 if value > 0 else -1
        right.annotate(text, (x, value), xytext=(0, 4 * side), textcoords="offset points",
                       ha="center", va="bottom" if value > 0 else "top", fontsize=9)
    right.set_title("A high count makes the next hand worth playing",
                    loc="left", fontsize=14, weight="bold", pad=14)
    right.set_xlabel("Count per deck left, before the cards are dealt", color=SOFT_INK)
    right.set_ylabel("Average result of the next hand, for a bet of 1", color=SOFT_INK)
    right.grid(axis="y", color=GRID, linewidth=1)
    right.set_axisbelow(True)
    right.tick_params(colors=SOFT_INK, length=0)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.legend(handles=[Patch(color=BLUE, label=f"The agent bets {max(bets)}"),
                          Patch(color=AXIS, label="The agent bets 1")],
                 loc="upper left", frameon=False)
    fig.tight_layout(w_pad=4)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def network(hands, curves, gaps, truth, path):
    """Left: learning with a network and with a table. Right: 16 against a 10, for each count."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    left.set_xscale("log")
    left.set_xlim(hands[0] * 0.8, hands[-1] * 1.3)
    draw_runs(left, hands, curves)
    left.set_title("The network needs far fewer hands",
                   loc="left", fontsize=14, weight="bold", pad=14)
    left.legend(loc="lower right", frameon=False)
    style_hands_axes(left)
    left.set_ylabel("Average result per hand, always betting 1", color=SOFT_INK)

    top = len(truth) // 2
    counts = range(-top, top + 1)
    for color, (name, runs) in zip((BLUE, ORANGE), gaps.items()):
        for i, run in enumerate(runs):
            right.plot(counts, run, color=color, linewidth=1.5, alpha=0.8,
                       zorder=3 if color == BLUE else 2,
                       label=f"{name}, {len(runs)} runs" if i == 0 else None)
    right.plot(counts, truth, color=INK, linewidth=2, dashes=(4, 3), zorder=4,
               label="Mean of the tables after 30 million hands")
    right.axhline(0, color=SOFT_INK, linewidth=1)
    low, high = right.get_ylim()
    right.set_ylim(low, high + 0.3 * (high - low))  # room for the legend
    right.set_title("After 1 million hands, the table's answers still jump",
                    loc="left", fontsize=14, weight="bold", pad=14)
    right.set_xlabel("Count per deck left, for a hard 16 against a 10", color=SOFT_INK)
    right.set_ylabel("Value of standing minus value of hitting", color=SOFT_INK)
    right.set_xticks(list(counts), [f"{c:+d}".replace("-", "\u2212") if c else "0" for c in counts])
    right.grid(axis="y", color=GRID, linewidth=1)
    right.set_axisbelow(True)
    right.tick_params(colors=SOFT_INK, length=0)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.legend(loc="upper left", frameon=False)
    fig.tight_layout(w_pad=4)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def deep(hands, curves, lines, effects, count_values, path):
    """Left: the networks that see every card get close to perfect play. Right: each card."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    left.set_xscale("log")
    left.set_xlim(hands[0] * 0.8, hands[-1] * 1.3)
    for name, value in lines.items():
        left.axhline(value, color=SOFT_INK, linewidth=1.5, dashes=(6, 4), zorder=1)
        left.annotate(f"{name} {value:.4f}".replace("-", "\u2212"), (hands[-1] * 1.25, value),
                      xytext=(0, 5), textcoords="offset points", ha="right", color=SOFT_INK)
    draw_runs(left, hands, curves)
    left.set_ylim(top=0)
    left.set_title("Seeing every card gets close to perfect play",
                   loc="left", fontsize=14, weight="bold", pad=14)
    left.legend(loc="lower right", frameon=False)
    style_hands_axes(left)
    left.set_ylabel("Average result per hand, minus the result\nof perfect play (always betting 1)",
                    color=SOFT_INK)

    names = ["Ace"] + [str(card) for card in range(2, 11)]
    groups = {1: (BLUE, "The count goes up by 1"), 0: (AXIS, "The count does not change"),
              -1: (ORANGE, "The count goes down by 1")}
    right.bar(names, effects, width=0.8, color=[groups[value][0] for value in count_values],
              zorder=2)
    right.axhline(0, color=SOFT_INK, linewidth=1)
    right.margins(y=0.14)
    for x, effect in enumerate(effects):
        text, side = f"{effect:+.4f}".replace("-", "\u2212"), 1 if effect > 0 else -1
        right.annotate(text, (x, effect), xytext=(0, 4 * side), textcoords="offset points",
                       ha="center", va="bottom" if effect > 0 else "top", fontsize=9)
    right.set_title("What the agent gains when one card is gone",
                    loc="left", fontsize=14, weight="bold", pad=14)
    right.set_xlabel("Card that leaves a full deck", color=SOFT_INK)
    right.set_ylabel("Change in the value of the next hand, for a bet of 1", color=SOFT_INK)
    right.yaxis.set_major_formatter(lambda y, _: f"{y:+.3f}".replace("-", "\u2212") if y else "0")
    right.grid(axis="y", color=GRID, linewidth=1)
    right.set_axisbelow(True)
    right.tick_params(colors=SOFT_INK, length=0)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.legend(handles=[Patch(color=color, label=label) for color, label in groups.values()],
                 loc="upper right", frameon=False)
    fig.tight_layout(w_pad=4)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def betting(rows, bets, ends, start, hands, path):
    """Left: the bets that make points grow. Right: what happens with each goal."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    top = len(bets) // 2
    shades = {bet: 0.12 + 0.88 * i / 6 for i, bet in enumerate([1, 2, 4, 8, 16, 32, 64])}
    for y, column in enumerate(bets.T):
        for x, bet in enumerate(column):
            left.add_patch(Rectangle((x + 0.03, y + 0.03), 0.94, 0.94, linewidth=0,
                                     color=BLUE, alpha=shades[bet]))
            left.text(x + 0.5, y + 0.52, bet, ha="center", va="center", weight="bold",
                      color="white" if shades[bet] > 0.6 else INK)
    left.set_xlim(0, len(bets))
    left.set_ylim(len(rows), 0)
    counts = [f"{c:+d}".replace("-", "\u2212") if c else "0" for c in range(-top, top + 1)]
    left.set_xticks([x + 0.5 for x in range(len(bets))], counts)
    left.set_yticks([y + 0.5 for y in range(len(rows))], [f"{points:,}" for points in rows])
    title = {"loc": "left", "fontsize": 14, "weight": "bold", "pad": 14}
    left.set_title("To make points grow: bet more when the count\n"
                   "is high and when you have more points", **title)
    left.set_xlabel("Count per deck left, before the cards are dealt", color=SOFT_INK)
    left.set_ylabel("Points the agent has", color=SOFT_INK)

    broke = [100 * (end == 0).mean() for end in ends.values()]
    colors = [AXIS if "Always" in name else BLUE for name in ends]
    right.barh(range(len(ends)), broke, height=0.4, color=colors, zorder=2)
    for y, (end, share) in enumerate(zip(ends.values(), broke)):
        right.annotate(f"{share:.0f}% broke. The middle player ends with {median(end):,.0f}. "
                       f"Average {end.mean():,.0f}",
                       (0, y), xytext=(0, -23), textcoords="offset points", va="center",
                       color=SOFT_INK, fontsize=9.5)
    right.set_yticks(range(len(ends)), list(ends))
    right.set_ylim(len(ends) - 0.3, -0.5)
    right.set_xlim(0, 100)
    right.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    right.set_title("The goal decides who goes broke\n"
                    f"(start with {start:,} points, {hands:,} hands)", **title)
    right.set_xlabel("Players who lost everything", color=SOFT_INK)
    right.grid(axis="x", color=GRID, linewidth=1)
    right.set_axisbelow(True)
    for ax in (left, right):
        ax.tick_params(colors=SOFT_INK, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(w_pad=3)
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
                letter, color, letter_color, _ = MOVES[policy((total, card, usable_ace), moves)]
                ax.add_patch(Rectangle((column + 0.03, row + 0.03), 0.94, 0.94,
                                       color=color, linewidth=0))
                ax.text(column + 0.5, row + 0.52, letter, color=letter_color,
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
    fig.legend(handles=[Patch(color=MOVES[move][1], label=f"{MOVES[move][0]} = {MOVES[move][3]}")
                        for move in MOVES if move in moves],
               loc="upper right", bbox_to_anchor=(0.985, 1.0), ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=3)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
