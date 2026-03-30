import logging
import re

from abl.harness.agent import Agent
from abl.harness.team import Team
from abl.metrics.collector import MetricsCollector
from abl.models import TaskConfig

logger = logging.getLogger(__name__)

ASSIGNMENT_PATTERN = re.compile(r"ASSIGNMENT\((\w+)\):\s*(.*?)(?=ASSIGNMENT\(\w+\):|$)", re.DOTALL)


def parse_assignments(text: str, analyst_ids: list[str]) -> dict[str, str]:
    matches = ASSIGNMENT_PATTERN.findall(text)
    if matches:
        assignments = {}
        for analyst_id, content in matches:
            content = content.strip()
            if analyst_id in analyst_ids and content:
                assignments[analyst_id] = content
        if assignments:
            return assignments

    logger.warning("No ASSIGNMENT markers found, falling back to broadcast")
    return {aid: text for aid in analyst_ids}


def run_task(team: Team, task: TaskConfig, collector: MetricsCollector,
             state_manager=None) -> "RunResult":
    from abl.models import RunResult
    from abl.config import render_prompt

    analyst_ids = list(team.analysts.keys())
    max_rounds = team.config.max_rounds

    # Render task prompt with input data
    rendered_prompt = render_prompt(task.prompt, **task.input_data)

    # Round 0: Lead receives task and decomposes
    lead_response = team.lead.act(rendered_prompt)
    collector.record_message(
        round=0, from_role="lead", to_role="ALL",
        message_type="assignment", content=lead_response.text,
        tokens=lead_response.tokens.total_tokens,
    )
    collector.add_agent_tokens("lead", lead_response.tokens.total_tokens)

    assignments = parse_assignments(lead_response.text, analyst_ids)
    final_output = lead_response.text
    num_rounds = 0

    for round_num in range(1, max_rounds + 1):
        round_tokens = 0

        # Fan out: analysts work on assignments
        findings = {}
        for analyst_id in analyst_ids:
            assignment = assignments.get(analyst_id, assignments.get(analyst_ids[0], ""))
            response = team.analysts[analyst_id].act(assignment)
            findings[analyst_id] = response.text
            collector.record_message(
                round=round_num, from_role=analyst_id, to_role="lead",
                message_type="finding", content=response.text,
                tokens=response.tokens.total_tokens,
            )
            collector.add_agent_tokens(analyst_id, response.tokens.total_tokens)
            round_tokens += response.tokens.total_tokens

        # Cross-review: analysts critique each other's findings before Lead synthesizes
        if team.config.sharing_level == "cross_review" and len(analyst_ids) >= 2:
            critiques = {}
            for i, analyst_id in enumerate(analyst_ids):
                # Each analyst reviews the next analyst's work (circular)
                peer_id = analyst_ids[(i + 1) % len(analyst_ids)]
                peer_findings = findings[peer_id]

                review_prompt = (
                    f"Your colleague ({peer_id.replace('_', ' ').title()}) "
                    f"produced the following findings:\n\n{peer_findings}\n\n"
                    f"Review their analysis critically:\n"
                    f"1. What did they get right?\n"
                    f"2. What did they miss or get wrong?\n"
                    f"3. How do their findings connect to or contradict your own?\n"
                    f"4. What should be investigated further based on the combined picture?"
                )
                review_response = team.analysts[analyst_id].act(review_prompt)
                critiques[analyst_id] = review_response.text

                collector.record_message(
                    round=round_num, from_role=analyst_id, to_role=peer_id,
                    message_type="cross_review", content=review_response.text,
                    tokens=review_response.tokens.total_tokens,
                )
                collector.add_agent_tokens(analyst_id, review_response.tokens.total_tokens)
                round_tokens += review_response.tokens.total_tokens

            # Lead gets both original findings AND cross-review critiques
            findings_text = "\n\n".join(
                f"FINDINGS FROM {aid.upper()}:\n{findings[aid]}\n\n"
                f"CROSS-REVIEW BY {aid.upper()} (of {analyst_ids[(i + 1) % len(analyst_ids)].upper()}'s work):\n{critiques[aid]}"
                for i, aid in enumerate(analyst_ids)
            )
        else:
            # Standard fan-in: Lead just gets findings
            findings_text = "\n\n".join(
                f"FINDINGS FROM {aid.upper()}:\n{text}"
                for aid, text in findings.items()
            )

        # Lead synthesizes
        synthesis_response = team.lead.act(findings_text)
        final_output = synthesis_response.text

        collector.record_message(
            round=round_num, from_role="lead", to_role="ALL",
            message_type="synthesis", content=final_output,
            tokens=synthesis_response.tokens.total_tokens,
        )
        collector.add_agent_tokens("lead", synthesis_response.tokens.total_tokens)
        collector.record_synthesis(round_num, final_output)
        round_tokens += synthesis_response.tokens.total_tokens
        collector.add_round_tokens(round_num, round_tokens)

        num_rounds = round_num

        # Check convergence
        if "FINAL ANSWER" in final_output:
            break

        # Generate and broadcast state updates for shared_state condition
        if team.config.sharing_level == "shared_state" and state_manager and "FINAL ANSWER" not in final_output:
            state_update, state_tokens = state_manager.generate_state_update(
                round_num=round_num,
                lead=team.lead,
                analysts=team.analysts,
                lead_synthesis=final_output,
            )
            collector.record_message(
                round=round_num, from_role="system", to_role="ALL",
                message_type="state_update", content=state_update,
                tokens=state_tokens,
            )
            collector.add_agent_tokens("state_overhead", state_tokens)
            round_tokens += state_tokens

            # Inject state update into each agent's message history
            state_injection = f"\n[STATE UPDATE]\n{state_update}\n[/STATE UPDATE]"
            for agent in [team.lead] + list(team.analysts.values()):
                agent.message_history.append(
                    {"role": "user", "content": state_injection}
                )
                agent.message_history.append(
                    {"role": "assistant", "content": "Acknowledged. I will incorporate this state update into my analysis."}
                )

        # Parse next round assignments from synthesis
        assignments = parse_assignments(final_output, analyst_ids)

    return RunResult(
        experiment="",
        condition="",
        task_id=task.id,
        task_complexity=task.complexity,
        replication=0,
        random_seed=0,
        models_used={},
        num_rounds=num_rounds,
        num_messages=collector.num_messages,
        total_tokens=collector.total_tokens,
        tokens_by_agent=dict(collector.tokens_by_agent),
        tokens_by_round=list(collector.tokens_by_round),
        wall_clock_seconds=0.0,
        final_output=final_output,
        messages=list(collector.messages),
        per_round_syntheses=list(collector.per_round_syntheses),
        timestamp="",
    )
