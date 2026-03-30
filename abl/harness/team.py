from abl.config import render_prompt
from abl.harness.agent import Agent
from abl.models import ConditionConfig, ModelConfig, TeamConfig

ANALYST_NAMES = ["analyst_a", "analyst_b", "analyst_c", "analyst_d"]


class Team:
    def __init__(self, lead: Agent, analysts: dict[str, Agent], config: TeamConfig):
        self.lead = lead
        self.analysts = analysts
        self.config = config

    @classmethod
    def from_config(cls, condition: ConditionConfig, models_registry: dict[str, ModelConfig],
                    prompts: dict[str, str], client, mission: str = "",
                    success_criteria: str = "") -> "Team":
        num_analysts = condition.team_size - 1
        analyst_names = ANALYST_NAMES[:num_analysts]
        team_config = TeamConfig(sharing_level=condition.sharing)

        def resolve_model(role: str) -> str:
            if "_default" in condition.models:
                model_name = condition.models["_default"]
            else:
                model_name = condition.models.get(role, list(condition.models.values())[0])
            return models_registry[model_name].model_id

        def build_team_description() -> str:
            lines = ["  - Lead: Decomposes task, assigns work, integrates findings."]
            for name in analyst_names:
                label = name.replace("_", " ").title()
                lines.append(f"  - {label}: Deep technical analysis. Independent perspective.")
            return "\n".join(lines)

        if condition.sharing == "isolated":
            system_prompt = prompts["isolated_agent"]
            lead = Agent(role="lead", model_id=resolve_model("lead"),
                         system_prompt=system_prompt, client=client)
            analysts = {
                name: Agent(role=name, model_id=resolve_model(name),
                            system_prompt=system_prompt, client=client)
                for name in analyst_names
            }
        else:
            briefing = render_prompt(
                prompts["shared_briefing"],
                mission=mission,
                team_description=build_team_description(),
                max_rounds=team_config.max_rounds,
                success_criteria=success_criteria,
            )
            lead_prompt = prompts["lead"] + "\n\n" + briefing
            lead = Agent(role="lead", model_id=resolve_model("lead"),
                         system_prompt=lead_prompt, client=client)
            analysts = {}
            for name in analyst_names:
                label = name.replace("_", " ").title()
                analyst_prompt = render_prompt(prompts["analyst"], role=label)
                analyst_prompt += "\n\n" + briefing
                analysts[name] = Agent(role=name, model_id=resolve_model(name),
                                       system_prompt=analyst_prompt, client=client)

        return cls(lead=lead, analysts=analysts, config=team_config)

    def reset_all(self) -> None:
        self.lead.reset()
        for analyst in self.analysts.values():
            analyst.reset()

    def all_agents(self) -> dict[str, Agent]:
        agents = {"lead": self.lead}
        agents.update(self.analysts)
        return agents
