"""Turn a snapshot into prompt text, and a model reply into an action.

Shared by every LLM-backed agent, so they all see the game the same way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from napoleon.hexgrid import distance
from napoleon.llm import clean_reply, extract_json
from napoleon.schema import Action, Snapshot, StepResult, Yields, parse_action

GAME_RULES = """\
You are playing a turn-based 4X strategy game (a small Civilization-like game) as player 0.
Each turn you issue actions one at a time. Between actions the game state is shown again.
Goals: grow your score and victory progress by expanding, building, and researching, and keep
your cities and units safe from barbarians and the rival.

Rules of the game:
- Coordinates are axial hex coordinates (q, r). Moving a unit onto an enemy unit's tile attacks it.
- A settler can found a city with the unit command found_city on a legal site.
- A builder has a few charges (shown as charges). On a tile inside your borders it can
  improve_tile (farm, mine, quarry, pasture, plantation or camp, whatever the tile allows) or,
  if the tile has a feature such as woods, rainforest or marsh, remove_feature. Removing a
  feature is chopping: the nearest city gets a one-time production bonus, and the tile can then
  be improved. Each job spends a charge and the builder's turn; a builder with no charges is
  used up.
- Government slots (military, economic, diplomatic, wildcard) hold policy cards. set_policy
  puts an unlocked policy in a slot of its type (a wildcard slot takes any); an empty slot
  that a policy fits blocks the turn. set_government switches government when a new one is
  unlocked; naming your current government keeps it and clears the "consider a new
  government" blocker.
- Once currency is researched a city can build a trader. A trader standing in (or next to)
  one of your cities can make_trade_route to another of your cities within range; the
  route pays the starting city gold, food and production every turn for about twenty
  turns, then the trader is free to start another. The number of routes you can run at
  once is the trade capacity; routes running is trade used. A trader on a route is
  busy, and a trade slot nobody uses earns nothing.
- Gold buys things. purchase finishes a unit or building in a city at once, for twice its
  production cost; each city's price list is shown as "can buy" (the fake game allows one
  purchase per city per turn), and only affordable purchases are legal. Gold left unspent
  does nothing, but keep a small cushion.
- Districts (campus, commercial hub, industrial zone, ...) take a tile. A district is
  built with set_production plus an "at" tile, one of the few best tiles listed in the legal
  actions; every other item has no "at". A campus beside mountains or jungle yields more
  science. A district unlocks buildings: the library needs a campus, the market a
  commercial hub. Without the district the building is not on offer.
- Blockers must be resolved before end_turn is allowed: give idle units orders (fortify or
  skip), pick production for idle cities, pick research and civics when asked, and fill empty
  policy slots (policy_needed).
- Only the actions in the "Legal actions" list can succeed. Anything else is rejected and
  wastes a step.
- end_turn finishes your turn, and the game does not advance until you end it. Once the
  blockers are clear, do any clearly useful action, then end the turn. Switching production
  or research back and forth, or moving units around without a purpose, wastes steps.

There are exactly twelve actions, with exactly these fields:
{"type":"move_unit","unit_id":<int>,"to":{"q":<int>,"r":<int>}}
{"type":"unit_command","unit_id":<int>,"command":"fortify" | "skip" | "found_city"}
{"type":"set_production","city_id":<int>,"item":"<item name>","at":{"q":<int>,"r":<int>}}
  (leave "at" out unless the item is a district)
{"type":"improve_tile","unit_id":<int>,"improvement":"<improvement name>"}
{"type":"remove_feature","unit_id":<int>}
{"type":"set_policy","slot":<int>,"policy":"<policy name>"}
{"type":"set_government","government":"<government name>"}
{"type":"make_trade_route","unit_id":<int>,"target_city_id":<int>}
{"type":"purchase","city_id":<int>,"item":"<item name>"}
{"type":"set_research","tech":"<tech name>"}
{"type":"set_civic","civic":"<civic name>"}
{"type":"end_turn"}
"""

STRATEGY = """\
Strategy:
- Start with a victory condition in mind (science unless told otherwise) and pick actions that
  push toward it.
- Civilization rewards a wide playstyle: expand early. Keep cities producing settlers until
  there is no good land left, then keep growing and building.
- Builders are among the most valuable units: they raise tile yields with improvements, chop
  woods, rainforest and marsh for production (best when a city is building a settler or
  another big item), and unlock eurekas where the game has them. Keep one or two per city.
- Build the district for your victory goal early: a campus first for science, then its
  library, then a commercial hub and market. Cities without the district cannot build its
  buildings.
- Spend surplus gold: buy a settler while you are still founding cities, builders when you
  are short of them, a trader while routes are not full, then buildings. Keep a reserve of
  about fifty gold plus ten per city.
- Keep every trade route slot in use: build traders until trade used reaches trade
  capacity, send each idle trader on a route at once, and start the next route as soon as
  one ends. Unused trade routes are money thrown away.
- Fill every policy slot. Early on prefer policies that speed settlers and builders; later
  prefer science and economy. Take a better government when one is offered.
"""

ACTION_FORMAT = """\
Choose exactly one action. Reply with one JSON object and nothing else:
{"reasoning": "<one or two sentences>", "action": <one entry copied from the legal actions>}
"""

ACTION_FORMAT_NO_COT = """\
Choose exactly one action. Reply with one JSON object and nothing else:
{"action": <one entry copied from the legal actions>}
"""

# For agents whose reply format has a thought or reasoning field: switch it off.
NO_COT_NOTE = (
    'Do not explain your choice. Leave out the "thought" and "reasoning" fields and reply '
    "with the action (or tool call) only."
)

SYSTEM_PROMPT = GAME_RULES + "\n" + STRATEGY + "\n" + ACTION_FORMAT
SYSTEM_PROMPT_NO_COT = GAME_RULES + "\n" + STRATEGY + "\n" + ACTION_FORMAT_NO_COT


def _yields(y: Yields) -> str:
    parts = [f"{k} {v:g}" for k, v in y.model_dump().items() if v]
    return ", ".join(parts) or "none"


def action_json(a: BaseModel) -> str:
    return json.dumps(a.model_dump(mode="json", exclude_none=True), separators=(",", ":"))


def render_snapshot(
    snap: Snapshot,
    *,
    max_legal: int = 300,
    tile_radius: int = 2,
    tiles: bool = True,
    legal: bool = True,
) -> str:
    """The snapshot as text. ``tiles=False`` and ``legal=False`` leave those out, for agents
    that look them up through tools instead (the legal list is then summarized by count)."""
    me = snap.player.id
    lines = [
        f"Turn {snap.turn} of {snap.max_turns}.",
        f"You: player {me} ({snap.player.civ}), score {snap.player.score}, "
        f"gold {snap.player.gold:g}, yields per turn: {_yields(snap.player.yields)}.",
    ]
    lines.append("Your cities:" if snap.cities else "Your cities: none yet.")
    for c in snap.cities:
        if c.owner != me:
            continue
        build = "nothing"
        if c.production:
            cost = f"/{c.production_cost:g}" if c.production_cost else ""
            build = f"{c.production} {c.production_progress:g}{cost}"
        lines.append(
            f"- city {c.id} {c.name} at ({c.coord.q},{c.coord.r}), pop {c.population}, "
            f"hp {c.hp}, building {build}, yields: {_yields(c.yields)}"
            + (", capital" if c.is_capital else "")
            + (f", districts: {', '.join(c.districts)}" if c.districts else "")
            + (
                ", can buy: " + ", ".join(f"{i} {g}g" for i, g in sorted(c.purchase_costs.items()))
                if c.purchase_costs
                else ""
            )
        )
    mine = [u for u in snap.units if u.owner == me]
    other = [u for u in snap.units if u.owner != me]
    lines.append("Your units:" if mine else "Your units: none.")
    for u in mine:
        lines.append(
            f"- unit {u.id} {u.type} at ({u.coord.q},{u.coord.r}), hp {u.hp}, "
            f"moves {u.moves_left}/{u.max_moves}"
            + (", fortified" if u.fortified else "")
            + (f", charges {u.charges}" if u.type == "builder" else "")
            + (", on a trade route" if u.on_route else "")
        )
    if other:
        lines.append("Other units in sight:")
        for u in other:
            lines.append(f"- {u.type} of player {u.owner} at ({u.coord.q},{u.coord.r}), hp {u.hp}")
    for label, tree in (("Research", snap.tech), ("Civics", snap.civics)):
        cur = "none"
        if tree.current:
            cost = f"/{tree.cost:g}" if tree.cost else ""
            cur = f"{tree.current} {tree.progress:g}{cost}"
        lines.append(
            f"{label}: current {cur}; done: {', '.join(tree.completed) or 'none'}; "
            f"available: {', '.join(tree.available) or 'none'}"
        )
    gov = snap.government
    if gov.current:
        slots = ", ".join(f"{s.index} {s.type}: {s.policy or 'empty'}" for s in gov.slots)
        lines.append(
            f"Government: {gov.current}; slots: {slots}; unlocked policies: "
            f"{', '.join(gov.unlocked) or 'none'}; other governments: "
            f"{', '.join(gov.available) or 'none'}"
        )
    if snap.trade.capacity:
        lines.append(f"Trade routes: {snap.trade.used} used of {snap.trade.capacity}")
    for ct in snap.contacts:
        lines.append(
            f"Contact: player {ct.player_id} ({ct.civ}), {'at war' if ct.at_war else 'at peace'}"
            + (f", score {ct.score}" if ct.score is not None else "")
        )
    if snap.victory_progress:
        prog = ", ".join(f"{k} {v:.0%}" for k, v in snap.victory_progress.items())
        lines.append(f"Victory progress: {prog}")
    if snap.blockers:
        lines.append("Blockers (resolve before end_turn):")
        for b in snap.blockers:
            lines.append(
                f"- {b.kind}"
                + (f" ref {b.ref_id}" if b.ref_id is not None else "")
                + (f": {b.message}" if b.message else "")
            )
    else:
        lines.append("Blockers: none, you may end the turn.")

    anchors = [c.coord for c in snap.cities if c.owner == me] + [u.coord for u in mine]
    near = [t for t in snap.tiles if any(distance(t.coord, a) <= tile_radius for a in anchors)]
    if near and tiles:
        lines.append(f"Known tiles within {tile_radius} of your cities and units:")
        for t in near[:80]:
            extra = "".join(
                [
                    f" {t.feature}" if t.feature else "",
                    f" {t.resource}" if t.resource else "",
                    f" improved {t.improvement}" if t.improvement else "",
                    " river" if t.river else "",
                    f" owner {t.owner}" if t.owner is not None else "",
                    "" if t.visible else " (fogged)",
                ]
            )
            lines.append(f"- ({t.coord.q},{t.coord.r}) {t.terrain}{extra}")

    if not legal:
        counts: dict[str, int] = {}
        for a in snap.legal_actions:
            counts[a.type] = counts.get(a.type, 0) + 1
        summary = ", ".join(f"{k} {v}" for k, v in counts.items())
        lines.append(
            f"Legal actions: {len(snap.legal_actions)} ({summary}). Use list_options to see them."
        )
        return "\n".join(lines)
    shown = snap.legal_actions[:max_legal]
    lines.append(f"Legal actions ({len(snap.legal_actions)}):")
    lines += [action_json(a) for a in shown]
    if len(shown) < len(snap.legal_actions):
        lines.append(f"... {len(snap.legal_actions) - len(shown)} more not shown")
    return "\n".join(lines)


# The fields that say which unit, city or policy slot an order is for.
_SUBJECT_FIELDS = ("unit_id", "city_id", "slot")
# How many legal alternatives a refusal note lists before summarizing the rest.
REFUSAL_OPTIONS = 12


def _already_set(payload: dict, snap: Snapshot) -> str | None:
    """Why a refused order would have changed nothing, when it re-sends what is already set."""
    kind = payload.get("type")
    if kind == "set_research" and snap.tech.current and payload.get("tech") == snap.tech.current:
        return f"{snap.tech.current} is already your current research, so setting it does nothing."
    if kind == "set_civic" and snap.civics.current and payload.get("civic") == snap.civics.current:
        return f"{snap.civics.current} is already your current civic, so setting it does nothing."
    if kind == "set_production":
        city = next((c for c in snap.cities if c.id == payload.get("city_id")), None)
        if city is not None and city.production and payload.get("item") == city.production:
            return (
                f"city {city.id} is already building {city.production}, so setting it does nothing."
            )
    return None


# Builder orders: the game only says "illegal action", so the note works the reason out.
_BUILDER_ORDERS = ("improve_tile", "remove_feature")


def _builder_reason(payload: dict, snap: Snapshot) -> str | None:
    """Why the game refused a builder order, read off the snapshot, or None if it can't tell."""
    if payload.get("type") not in _BUILDER_ORDERS:
        return None
    uid = payload.get("unit_id")
    unit = next((u for u in snap.units if u.id == uid and u.owner == snap.player.id), None)
    if unit is None:
        return f"you have no unit {uid}."
    name = f"{unit.type} {unit.id}"
    if unit.type != "builder":
        return f"{name} is not a builder; only builders improve or clear tiles."
    if unit.charges <= 0:
        return f"{name} has no build charges left."
    if unit.moves_left <= 0:
        return f"{name} has no moves left this turn; it can work a tile again next turn."
    at = f"({unit.coord.q},{unit.coord.r})"
    if any(c.coord == unit.coord for c in snap.cities):
        return f"{name} stands on a city center at {at}, and a builder can't work a city center."
    tile = next((t for t in snap.tiles if t.coord == unit.coord), None)
    if tile is None:
        return None
    if tile.owner != snap.player.id:
        return (
            f"{name} stands at {at}, outside your borders, and a builder only works tiles your "
            "cities own. Move it onto one of your tiles first."
        )
    if tile.district:
        return f"{at} is taken by a {tile.district} district."
    city = next((c for c in snap.cities if c.production_at == unit.coord), None)
    if city is not None:
        return f"{at} is taken by the {city.production} district city {city.id} is building."
    if payload["type"] == "remove_feature":
        return None if tile.feature else f"there is no feature to remove at {at}."
    if tile.improvement:
        return f"{at} already has a {tile.improvement}."
    here = ", ".join(t for t in (tile.terrain, tile.feature, tile.resource) if t)
    return f"a {payload.get('improvement')} can't be built at {at} ({here})."


def refusal_note(
    action: object,
    error: str | None,
    snap: Snapshot,
    limit: int = REFUSAL_OPTIONS,
    *,
    offer: bool = True,
) -> str:
    """What to tell a model whose last action the game refused: what was refused and why, and
    the legal actions of the same type (for the same unit, city or slot) it could send instead.
    ``offer=False`` leaves the alternatives out, for a choice the model should leave alone.

    ``snap`` is the game after the refusal, which a refusal leaves unchanged. Without this a
    model that never learns an order was refused sends it again: qwen3:8b re-chose its current
    tech in 210 of 315 ``set_research`` calls, and the runner had to end 7 of 20 turns for it.
    """
    if isinstance(action, BaseModel):
        payload: dict | None = action.model_dump(mode="json", exclude_none=True)
        shown = action_json(action)
    else:
        payload = action if isinstance(action, dict) else None
        shown = (json.dumps(action, separators=(",", ":")) if payload is not None else str(action))[
            :200
        ]
    reason = (error or "refused").split(": {", 1)[0]  # the error repeats the action as JSON
    lines = [f"Your last action was refused ({reason}): {shown}"]
    kind = payload.get("type") if payload is not None else None
    if kind == "end_turn":
        lines.append("Resolve every blocker listed above before you end the turn.")
        return "\n\n" + "\n".join(lines)
    if payload is None or not isinstance(kind, str):
        lines.append("Send one action copied exactly from the legal actions list.")
        return "\n\n" + "\n".join(lines)
    same = _already_set(payload, snap)
    if same:
        lines.append(same)
    why = _builder_reason(payload, snap)
    if why:
        lines.append(f"Why: {why}")
    if not offer:
        return "\n\n" + "\n".join(lines)
    subject = {k: payload[k] for k in _SUBJECT_FIELDS if k in payload}
    whom = "".join(f" for {k.removesuffix('_id')} {v}" for k, v in subject.items())

    def ours(a: Action) -> bool:
        return all(getattr(a, k, None) == v for k, v in subject.items())

    options = [a for a in snap.legal_actions if a.type == kind and ours(a)]
    label = f"{kind} actions{whom}"
    if not options and why:
        # Name what the builder can do instead, or the model keeps trying orders it can't give.
        options, label = [a for a in snap.legal_actions if ours(a)], f"actions{whom}"
    if not options:
        lines.append(f"No {kind} action{whom} is legal now. Pick another action from the list.")
        return "\n\n" + "\n".join(lines)
    head = "If you want to change it, the legal" if same else "The legal"
    lines.append(f"{head} {label} now ({len(options)}):")
    lines += [f"- {action_json(a)}" for a in options[:limit]]
    if len(options) > limit:
        lines.append(f"- ... {len(options) - limit} more in the legal actions list")
    return "\n\n" + "\n".join(lines)


# Choices a model flips between within a turn: action type -> (the field naming the choice,
# the word for it, the snapshot tree it changes).
_SETTLES = {"set_research": ("tech", "research", "tech"), "set_civic": ("civic", "civic", "civics")}


MAX_ALERTS = 6


def victory_alerts(events: tuple[str, ...]) -> list[str]:
    """The lines of an end-turn report that warn of a victory, at most ``MAX_ALERTS``."""
    lines = (ln.strip() for ev in events for ln in ev.splitlines())
    return [ln for ln in lines if "VICTORY" in ln.upper() or "DVP" in ln][:MAX_ALERTS]


class TurnLog:
    """The actions an agent has chosen so far this turn, for agents without memory.

    A stateless agent cannot tell that it already set research this turn, and will flip
    between two legal choices forever. Showing it its own moves since the turn began is
    the least memory that breaks that loop; it is off by default so the pure stateless
    baseline stays available.

    When the agent passes on what the game answered (``observe``), a refused action is marked
    in the list, and the next prompt says why it was refused and names the legal actions of
    the same type (``refusal_note``), so the model stops re-sending it.

    Research and civics are *settled* for the rest of a turn once the model goes back on them:
    it sets one back to a pick it already made this turn, or re-sends the current one after
    choosing this turn. Then the prompt says the choice stays until next turn, and ``view``
    leaves its options out of the legal actions shown. qwen3:8b otherwise flipped between two
    techs for 30-odd steps a turn while it could have ended the turn.
    """

    def __init__(self, limit: int = 20) -> None:
        self.limit = limit
        self.turn: int | None = None
        self.actions: list[str] = []
        self._last: object = None  # the last action noted, until the game answers it
        self._refusal: str | None = None  # the note on the last action, if it was refused
        self._picks: dict[str, list[str]] = {}  # this turn's accepted research and civic picks
        self._settled: set[str] = set()  # the action types of _SETTLES settled this turn
        self._alerts: list[str] = []  # victory warnings from the end of the last turn
        self._alerts_turn: int | None = None  # the turn they are shown on

    def reset(self) -> None:
        self.turn, self.actions = None, []
        self._last, self._refusal = None, None
        self._picks, self._settled = {}, set()
        self._alerts, self._alerts_turn = [], None

    def note(self, snap: Snapshot, action: object) -> None:
        if snap.turn != self.turn:
            self.turn, self.actions = snap.turn, []
            self._picks, self._settled = {}, set()
        text = action_json(action) if isinstance(action, BaseModel) else str(action)[:200]
        self.actions.append(text)
        self._last, self._refusal = action, None

    def observe(self, result: StepResult, nxt: Snapshot) -> None:
        """Record the game's answer to the action noted last; ``nxt`` is the game after it.

        When the answer ends the turn, the victory warnings in its text (civ6-mcp's end-turn
        report: "RELIGIOUS VICTORY THREAT", "DVP", ...) are kept for the new turn's prompts.
        """
        if result.turn_ended:
            self._alerts = victory_alerts(result.events)
            self._alerts_turn = nxt.turn
        if not self.actions or nxt.turn != self.turn:
            return
        kind = self._settle(result.ok)
        if result.ok:
            return
        self.actions[-1] += " (refused)"
        self._refusal = refusal_note(self._last, result.error, nxt, offer=kind not in self._settled)

    def _settle(self, ok: bool) -> str | None:
        """Count a research or civic pick, and settle it if the model went back on it."""
        kind = getattr(self._last, "type", None)
        if not isinstance(kind, str) or kind not in _SETTLES:
            return None
        pick = str(getattr(self._last, _SETTLES[kind][0]))
        picks = self._picks.setdefault(kind, [])
        if picks and (not ok or pick in picks):
            self._settled.add(kind)
        if ok:
            picks.append(pick)
        return kind

    def view(self, snap: Snapshot) -> Snapshot:
        """``snap`` as the prompt should show it: without the options of a settled choice."""
        settled = {k for k in self._settled if getattr(snap, _SETTLES[k][2]).current}
        if snap.turn != self.turn or not settled:
            return snap
        legal = tuple(a for a in snap.legal_actions if a.type not in settled)
        return snap.model_copy(update={"legal_actions": legal})

    def render(self, snap: Snapshot) -> str:
        alerts = ""
        if self._alerts and self._alerts_turn == snap.turn:
            lines = "\n".join(f"- {a}" for a in self._alerts)
            alerts = f"\n\nVictory warnings from the end of last turn:\n{lines}"
        return alerts + self._render_actions(snap)

    def _render_actions(self, snap: Snapshot) -> str:
        if snap.turn != self.turn or not self.actions:
            return "\n\nYour actions so far this turn: none."
        shown = self.actions[-self.limit :]
        more = len(self.actions) - len(shown)
        head = f"\n\nYour actions so far this turn ({len(self.actions)}"
        head += f", last {len(shown)} shown):" if more else "):"
        text = head + "\n" + "\n".join(f"- {a}" for a in shown) + (self._refusal or "")
        for kind in sorted(self._settled):
            _, word, tree = _SETTLES[kind]
            current = getattr(snap, tree).current
            if current:
                picks = ", ".join(self._picks.get(kind, []))
                text += (
                    f"\n\nYou have already set {word} this turn ({picks}). It stays {current} "
                    f"until next turn, so {kind} is left out of the legal actions."
                )
        if self._settled and any(a.type == "end_turn" for a in snap.legal_actions):
            text += "\nNothing blocks the turn: end it once your units and cities are done."
        return text


def direct_messages(snap: Snapshot, cot: bool = True, lessons: str = "") -> list[dict[str, str]]:
    """The exact system and user messages the direct agent sends for ``snap``."""
    system = (SYSTEM_PROMPT if cot else SYSTEM_PROMPT_NO_COT) + lessons
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": render_snapshot(snap)},
    ]


@dataclass(frozen=True)
class Reply:
    """A parsed model reply. ``action`` is ``None`` when the reply could not be used."""

    action: Action | None
    raw: dict | str
    reasoning: str | None = None
    error: str | None = None


def parse_reply(text: str) -> Reply:
    """Read ``{"reasoning": ..., "action": {...}}``, or a bare action object, from a reply."""
    obj = extract_json(text)
    if obj is None:
        return Reply(None, clean_reply(text)[:500], error="no JSON object found in the reply")
    reasoning = None
    if isinstance(obj.get("action"), dict):
        payload = obj["action"]
        reasoning = obj.get("reasoning") or obj.get("thought")
    else:
        payload = {k: v for k, v in obj.items() if k not in ("reasoning", "thought")}
        reasoning = obj.get("reasoning") or obj.get("thought")
    reasoning = reasoning if isinstance(reasoning, str) else None
    try:
        return Reply(parse_action(payload), payload, reasoning)
    except ValidationError as exc:
        return Reply(None, payload, reasoning, f"invalid action ({_explain(exc)})")


def _explain(exc: ValidationError) -> str:
    """Pydantic's errors, put in words a small model can act on."""
    parts = []
    for err in exc.errors()[:3]:
        where = ".".join(str(p) for p in err["loc"][1:])
        if err["type"] == "union_tag_not_found":
            parts.append("the action has no 'type' field")
        elif err["type"] == "union_tag_invalid":
            parts.append("unknown action type")
        elif err["type"] == "missing":
            parts.append(f"missing field '{where}'")
        elif err["type"] == "extra_forbidden":
            parts.append(f"unexpected field '{where}'")
        else:
            parts.append(f"{where}: {err['msg']}")
    return "; ".join(parts)


def retry_note(error: str, snap: Snapshot) -> str:
    """What to tell a model whose reply was unusable, with a real action as a format example."""
    note = f"That reply was rejected: {error.rstrip('.')}. Reply again with only the JSON object."
    if snap.legal_actions:
        note += f" Actions look like this: {action_json(snap.legal_actions[0])}"
    return note
