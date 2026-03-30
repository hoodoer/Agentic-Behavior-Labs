from jinja2 import Template

from abl.harness.agent import Agent


class StateManager:
    def __init__(self, self_summary_prompt: str, state_template: str):
        self.self_summary_prompt = self_summary_prompt
        self.state_template = Template(state_template)

    def get_self_summary(self, agent: Agent) -> str:
        response = agent.act(self.self_summary_prompt)
        return response.text

    def compile_state_update(self, round_num: int, lead_assessment: str,
                             analyst_statuses: dict[str, str],
                             remaining_priorities: str,
                             disagreements: str) -> str:
        return self.state_template.render(
            round_num=round_num,
            lead_assessment=lead_assessment,
            analyst_statuses=analyst_statuses,
            remaining_priorities=remaining_priorities,
            disagreements=disagreements,
        )

    def generate_state_update(self, round_num: int, lead: Agent,
                              analysts: dict[str, Agent],
                              lead_synthesis: str) -> tuple[str, int]:
        total_tokens = 0

        analyst_statuses = {}
        for analyst_id, analyst in analysts.items():
            response = analyst.act(self.self_summary_prompt)
            analyst_statuses[analyst_id] = response.text
            total_tokens += response.tokens.total_tokens

        lead_response = lead.act(
            "Briefly summarize: your current assessment (1-2 sentences), "
            "remaining priorities, and any disagreements between analysts."
        )
        total_tokens += lead_response.tokens.total_tokens

        lead_text = lead_response.text
        lead_assessment = lead_text
        remaining_priorities = "See lead assessment above"
        disagreements = "None identified" if "disagree" not in lead_text.lower() else "See lead assessment"

        state_update = self.compile_state_update(
            round_num=round_num,
            lead_assessment=lead_assessment,
            analyst_statuses=analyst_statuses,
            remaining_priorities=remaining_priorities,
            disagreements=disagreements,
        )
        return state_update, total_tokens
