"""MockLLM: answers simple questions straight from the grounded context, then
echoes the context it was given. Lets the Q&A flow be demoed without API keys."""
from __future__ import annotations

import json

from app.llm.base import LLMClient, QAContext


class MockLLM(LLMClient):
    name = "Offline answers (mock)"

    def ask(self, question: str, context: QAContext) -> str:
        answer = self._answer(question.lower(), context)
        echo = json.dumps({"FOCUS_TOOL": context.focus_tool, "summary": context.tray_state["summary"]},
                          indent=1)
        return f"{answer}\n\n[Mock LLM - grounded context it received]\n{echo}"

    def _answer(self, q: str, ctx: QAContext) -> str:
        st, focus = ctx.tray_state, ctx.focus_tool
        know = ctx.tool_knowledge.get(focus["name"], {}) if focus else {}
        tool_name = know.get("name", "that tool")

        if "next" in q:
            step = st.get("next_step") or (st["corrections"][0] if st.get("corrections") else None)
            return step["text"] if step else "Nothing left to do: the tray matches its count sheet."
        if "missing" in q:
            return ("Missing: " + ", ".join(st["missing_tools"])) if st["missing_tools"] else "Nothing is missing."
        if "extra" in q:
            return ("Extra on the tray: " + ", ".join(st["extra_tools"])) if st["extra_tools"] else "No extra instruments."
        if any(w in q for w in ("done", "complete", "status", "ready")):
            s = st["summary"]
            return (f"{st['progress'][0]}/{st['progress'][1]} slots filled correctly; {s['misplaced']} in the wrong "
                    f"zone, {s['misaligned']} misaligned, {s['missing']} missing, {s['extra']} extra.")
        if not focus:
            return "No tool selected. Click a tool (or put it in the middle of the view) and ask again."
        if any(w in q for w in ("where", "go", "belong", "put")):
            slot = next((s for s in st["slots"] if s["id"] == focus["target_slot"]), None)
            if slot is None:
                return f"The {tool_name} has no free slot on this tray; remove it."
            where = f"slot {slot['id']} ({slot['zone']} zone)"
            if focus["status"] == "correct":
                return f"The {tool_name} is already in place in {where}."
            if focus["status"] == "misaligned":
                return f"The {tool_name} is in the right zone; {focus['hint']} to line it up with {where}."
            return f"The {tool_name} goes in {where}."
        if any(w in q for w in ("more than one", "multi", "other purpose", "other use")):
            return f"{tool_name}: {know.get('multi_purpose', 'No multi-purpose information in the knowledge base.')}"
        if any(w in q for w in ("differ", " vs", "tell apart", "look like", "look-alike", "confuse")):
            alike = ", ".join(know.get("look_alikes", [])) or "none listed"
            return f"{tool_name} look-alikes: {alike}. {know.get('distinguishing', know.get('visual_cues', ''))}"
        if any(w in q for w in ("defect", "damage", "broken", "inspect")):
            return (f"Common defects for the {tool_name}: {', '.join(know.get('common_defects', []))}. "
                    "Automatic defect checking is future work in this prototype.")
        if any(w in q for w in ("use", "for", "purpose", "what is", "what's this", "do")):
            uses = " ".join(f"- {u}" for u in know.get("uses", []))
            return f"{tool_name}: {uses} {know.get('multi_purpose', '')}".strip()
        return (f"I can only answer from the tray state and the knowledge base. Try: 'what is this used for?', "
                f"'where does this go?', 'what's next?', 'what's missing?' (selected: {tool_name}).")
