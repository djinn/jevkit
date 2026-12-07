"""Report writers: JSON, CSV, Markdown and self-contained HTML (SPECS.md §10).

Every format is built from the same result dictionary, so a number cannot be right
in the HTML and wrong in the CSV. Two habits worth pointing out:

* the Markdown scorecard prints the §10 target next to the measurement *and* the
  verdict, including "not measured" - a table that quietly omits the row it failed
  is worse than no table;
* the HTML has no external assets, no scripts and no web fonts. It is one file
  that opens in a browser on a machine with no network, which is the machine this
  product is for.
"""

from __future__ import annotations

import csv
import html
import io
import json
import os
from typing import Any, Mapping, Sequence

__all__ = [
    "is_comparison",
    "scorecard_rows",
    "to_comparison_csv",
    "to_comparison_markdown",
    "to_csv",
    "to_html",
    "to_json",
    "to_markdown",
    "write_reports",
]

COMPARISON_CAVEAT = (
    "A comparison ranks these models against each other, not against the state of the art: "
    "every row is a model someone ran here, on one split, and a baseline beating another "
    "baseline says nothing about whether either is good enough to ship."
)

def scorecard_rows(result: Mapping[str, Any]) -> list[tuple[str, float | None, str]]:
    """The §10 scorecard, with the rows this run cannot measure left empty."""

    headline = result.get("headline", {})
    offline = result.get("offline") or {}
    external_bytes: float | None
    if offline.get("guard"):
        external_bytes = 0.0 if not offline.get("outbound_attempts") else None
    else:
        external_bytes = None
    return [
        ("Relative decision quality (Macro-F1)", headline.get("macro_f1"), ">= 0.95"),
        ("Structured output validity (coverage)", headline.get("coverage"), "= 1.0"),
        ("CPU P95 latency (ms)", headline.get("latency_p95_ms"), "<= 200"),
        ("GPU P95 latency (ms)", None, "<= 50"),
        ("Training and deployment (minutes)", None, "<= 60"),
        ("External data transfer (bytes)", external_bytes, "= 0"),
    ]


def to_json(result: Mapping[str, Any]) -> str:
    return json.dumps(result, indent=2, sort_keys=True, default=_json_default) + "\n"


def to_csv(result: Mapping[str, Any]) -> str:
    """One row per repeat plus the aggregate: the shape a spreadsheet wants."""

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "model",
            "model_version",
            "dataset",
            "split",
            "run",
            "n",
            "answered",
            "abstained",
            "coverage",
            "accuracy",
            "macro_f1",
            "micro_f1",
            "weighted_f1",
            "selective_accuracy",
            "ece",
            "brier",
            "latency_p50_ms",
            "latency_p95_ms",
            "latency_p99_ms",
            # The licence travels with the numbers: a CSV pasted into a deck is
            # still a derived work, and the spreadsheet has no footnote field.
            "licence",
            "licence_revision",
            "redistribution",
        ]
    )
    model = result.get("model", {})
    dataset = result.get("dataset", {})
    licence = result.get("licence") or {}
    for run in result.get("runs", []):
        writer.writerow(
            [
                model.get("name"),
                model.get("version"),
                dataset.get("id"),
                dataset.get("split"),
                run.get("run"),
                run.get("n"),
                run.get("answered"),
                run.get("abstained"),
                run.get("coverage"),
                run.get("accuracy"),
                run.get("macro_f1"),
                run.get("micro_f1"),
                run.get("weighted_f1"),
                run.get("selective_accuracy"),
                (run.get("calibration") or {}).get("ece"),
                (run.get("calibration") or {}).get("brier"),
                (run.get("latency_ms") or {}).get("p50"),
                (run.get("latency_ms") or {}).get("p95"),
                (run.get("latency_ms") or {}).get("p99"),
                ", ".join(licence.get("spdx") or []) or "unknown",
                licence.get("revision"),
                licence.get("redistribution", "unknown"),
            ]
        )
    return buffer.getvalue()


def to_markdown(result: Mapping[str, Any]) -> str:
    model = result.get("model", {})
    dataset = result.get("dataset", {})
    headline = result.get("headline", {})
    interval = result.get("accuracy_interval", {})
    aggregate = result.get("aggregate", {})
    hardware = result.get("hardware", {})
    lines: list[str] = [
        f"# Jevkit Bench report: {model.get('name', 'unknown')} on {dataset.get('id', 'local')}",
        "",
        f"Generated {result.get('created_at', 'unknown')} by Jevkit Bench "
        f"{result.get('runtime', {}).get('jevkit_bench', '?')}.",
        "",
        "## Headline",
        "",
        "| Metric | Value | SPECS.md §10 target | Status |",
        "| ------ | ----- | ------------------- | ------ |",
    ]
    for label, value, target in scorecard_rows(result):
        lines.append(f"| {label} | {_fmt(value)} | {target} | {_status(value, target)} |")
    lines.extend(
        [
            "",
            f"Accuracy: **{_percent(headline.get('accuracy'))}** "
            f"({interval.get('low', 0):.3f}-{interval.get('high', 0):.3f} at "
            f"{_percent(interval.get('confidence'))} confidence, "
            f"{interval.get('samples', 0)} bootstrap resamples).",
            "",
            f"Coverage: {_percent(headline.get('coverage'))} of requests answered, "
            f"{_percent(headline.get('abstention_rate'))} abstained. Accuracy counts an "
            "abstention as incorrect; the selective numbers below do not.",
            "",
            f"Repeats: {aggregate.get('runs', 0)}; accuracy spread "
            f"{aggregate.get('accuracy', {}).get('min', 0):.4f}-"
            f"{aggregate.get('accuracy', {}).get('max', 0):.4f}.",
            "",
        ]
    )
    if aggregate.get("identical_repeats"):
        lines.append(
            "All repeats were identical: this adapter is deterministic, so the interval "
            "reflects the size of the test set rather than run-to-run noise."
        )
        lines.append("")

    first_run = (result.get("runs") or [{}])[0]
    per_class = first_run.get("per_class") or {}
    if per_class:
        lines.extend(
            [
                "## Per class",
                "",
                "| Label | Support | Precision | Recall | F1 |",
                "| ----- | ------- | --------- | ------ | -- |",
            ]
        )
        for label, metrics in sorted(per_class.items()):
            lines.append(
                f"| {label} | {metrics.get('support', 0)} | {_fmt(metrics.get('precision'))} | "
                f"{_fmt(metrics.get('recall'))} | {_fmt(metrics.get('f1'))} |"
            )
        lines.append("")

    confusion = first_run.get("confusion") or {}
    if confusion:
        labels = sorted({*confusion} | {predicted for row in confusion.values() for predicted in row})
        header = "| truth \\ predicted | " + " | ".join(labels) + " |"
        rule = "| --- | " + " | ".join("---" for _ in labels) + " |"
        lines.extend(["## Confusion matrix", "", header, rule])
        for truth in labels:
            cells = [str(confusion.get(truth, {}).get(predicted, 0)) for predicted in labels]
            lines.append(f"| {truth} | " + " | ".join(cells) + " |")
        lines.append("")

    latency = first_run.get("latency_ms") or {}
    lines.extend(
        [
            "## Latency and calibration",
            "",
            f"- P50 / P95 / P99: {_fmt(latency.get('p50'))} / {_fmt(latency.get('p95'))} / "
            f"{_fmt(latency.get('p99'))} ms",
            f"- Throughput: {_fmt(first_run.get('throughput_per_second'))} decisions/s",
            f"- ECE: {_fmt((first_run.get('calibration') or {}).get('ece'))}; "
            f"Brier: {_fmt((first_run.get('calibration') or {}).get('brier'))}",
            "",
        ]
    )

    failures = first_run.get("failures") or []
    if failures:
        lines.extend(["## Failure examples", ""])
        for failure in failures:
            lines.append(
                f"- `{failure.get('example_id')}` truth **{failure.get('truth')}**, "
                f"predicted **{failure.get('prediction')}** at "
                f"{_fmt(failure.get('confidence'))}: {failure.get('question')}"
            )
        lines.append("")

    lines.extend(_licence_lines(result))

    lines.extend(
        [
            "## Reproducibility",
            "",
            f"- Dataset: {dataset.get('id')} ({dataset.get('split')} split), "
            f"{dataset.get('examples')} examples, sha256 `{dataset.get('sha256')}`",
            f"- Model: {model.get('name')} {model.get('version')}; "
            f"{model.get('note', 'no note supplied')}",
            f"- Fitting: {result.get('fitting') or 'no fitting performed'}",
            f"- Seed {result.get('config', {}).get('seed')}, "
            f"{result.get('config', {}).get('repeats')} repeats, "
            f"{result.get('config', {}).get('bootstrap_samples')} bootstrap samples",
            f"- Hardware: {hardware.get('platform')}, {hardware.get('cpu_count')} CPUs, "
            f"{hardware.get('ram_gb')} GB RAM, GPU: {hardware.get('gpu')}",
            f"- Energy per decision: {hardware.get('energy_note', 'not reported')}",
            "",
            "## Caveats",
            "",
        ]
    )
    notes = _caveats(result)
    lines.extend(f"- {note}" for note in notes)
    lines.append("")
    return "\n".join(lines)


def is_comparison(result: Mapping[str, Any]) -> bool:
    """True when this result came from ``compare`` rather than a single run.

    A comparison nests one complete run per model under ``results``. The
    single-run writer read that shape as a report with no metadata at all and
    produced a page of "not measured" - the numbers were in the JSON, but the
    page a human reads said the opposite of what happened.
    """

    return isinstance(result.get("results"), Mapping) and isinstance(
        result.get("comparisons"), Mapping
    )


def to_comparison_csv(result: Mapping[str, Any]) -> str:
    """One row per model per repeat, with the paired comparison alongside."""

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "model",
            "kind",
            "baseline",
            "dataset",
            "split",
            "run",
            "n",
            "answered",
            "abstained",
            "coverage",
            "accuracy",
            "macro_f1",
            "selective_accuracy",
            "ece",
            "brier",
            "latency_p95_ms",
            "vs_baseline",
            "difference_low",
            "difference_high",
            "significant",
            "licence",
            "licence_revision",
            "redistribution",
        ]
    )
    licence = result.get("licence") or {}
    baseline = result.get("baseline")
    for name, model_result in (result.get("results") or {}).items():
        model = model_result.get("model", {})
        dataset = model_result.get("dataset", {})
        comparison = (result.get("comparisons") or {}).get(name) or {}
        for run in model_result.get("runs", []):
            writer.writerow(
                [
                    name,
                    model.get("kind"),
                    "yes" if name == baseline else "no",
                    dataset.get("id"),
                    dataset.get("split"),
                    run.get("run"),
                    run.get("n"),
                    run.get("answered"),
                    run.get("abstained"),
                    run.get("coverage"),
                    run.get("accuracy"),
                    run.get("macro_f1"),
                    run.get("selective_accuracy"),
                    (run.get("calibration") or {}).get("ece"),
                    (run.get("calibration") or {}).get("brier"),
                    (run.get("latency_ms") or {}).get("p95"),
                    comparison.get("difference"),
                    comparison.get("low"),
                    comparison.get("high"),
                    "" if not comparison else ("yes" if comparison.get("significant") else "no"),
                    ", ".join(licence.get("spdx") or []) or "unknown",
                    licence.get("revision"),
                    licence.get("redistribution", "unknown"),
                ]
            )
    return buffer.getvalue()


def to_comparison_markdown(result: Mapping[str, Any]) -> str:
    baseline = result.get("baseline")
    results = result.get("results") or {}
    dataset = _shared(result, "dataset")
    hardware = result.get("hardware", {})
    config = result.get("config", {})
    lines: list[str] = [
        f"# Jevkit Bench comparison: {len(results)} models on {dataset.get('id', 'local')}",
        "",
        f"Generated {result.get('created_at', 'unknown')} by Jevkit Bench "
        f"{_shared(result, 'runtime').get('jevkit_bench', '?')}.",
        "",
        f"Baseline for the paired difference: **{baseline}**. Every model scored the same "
        f"{dataset.get('examples', 'unknown')} examples in the same order.",
        "",
        "## Headline",
        "",
        "| Model | Kind | Accuracy | 95% CI | Macro-F1 | §10 (>= 0.95) | Coverage | P95 (ms) | "
        "ECE | vs baseline | Significant |",
        "| ----- | ---- | -------- | ------ | -------- | ------------- | -------- | -------- | "
        "--- | ----------- | ----------- |",
    ]
    for name, model_result in results.items():
        headline = model_result.get("headline", {})
        interval = model_result.get("accuracy_interval", {})
        comparison = (result.get("comparisons") or {}).get(name)
        if comparison is None:
            verdict = "baseline"
            significant = "-"
        else:
            verdict = f"{comparison['difference']:+.4f}"
            significant = "yes" if comparison.get("significant") else "no"
        model = model_result.get("model", {})
        lines.append(
            f"| {name} | {model.get('kind', 'unknown')} | "
            f"{_fmt(headline.get('accuracy'))} | "
            f"{_fmt(interval.get('low'), 3)}-{_fmt(interval.get('high'), 3)} | "
            f"{_fmt(headline.get('macro_f1'))} | "
            f"{_status(headline.get('macro_f1'), '>= 0.95')} | "
            f"{_percent(headline.get('coverage'))} | "
            f"{_fmt(headline.get('latency_p95_ms'), 3)} | "
            f"{_fmt(headline.get('ece'))} | {verdict} | {significant} |"
        )
    lines.extend(
        [
            "",
            "Accuracy counts an abstention as incorrect; the coverage column says how much "
            "of the test set was answered at all.",
            "",
            "## What the difference column means",
            "",
            "Differences are paired percentile bootstrap intervals over the same examples "
            "('significant' means the interval excludes zero). A significant positive "
            "difference says this model beat the baseline on this split, not that it is "
            "good: §10 sets its targets against a deployment, and every row above is "
            "measured against them individually.",
            "",
        ]
    )
    for name, model_result in results.items():
        fitting = model_result.get("fitting")
        if fitting:
            lines.append(f"- `{name}` fitting: {fitting}")
    if any(model_result.get("fitting") for model_result in results.values()):
        lines.append("")

    lines.extend(_licence_lines(result))
    lines.extend(
        [
            "## Reproducibility",
            "",
            f"- Dataset: {dataset.get('id')} ({dataset.get('split')} split), "
            f"{dataset.get('examples')} examples, sha256 `{dataset.get('sha256')}`",
            f"- Models: {', '.join(f'`{name}`' for name in results)}",
            f"- Seed {config.get('seed')}, {config.get('repeats')} repeats per model, "
            f"{config.get('bootstrap_samples')} bootstrap samples, "
            f"{_percent(config.get('confidence'))} intervals",
            f"- Hardware: {hardware.get('platform')}, {hardware.get('cpu_count')} CPUs, "
            f"{hardware.get('ram_gb')} GB RAM, GPU: {hardware.get('gpu')}",
            f"- Energy per decision: {hardware.get('energy_note', 'not reported')}",
            "",
            "## Caveats",
            "",
        ]
    )
    lines.extend(f"- {note}" for note in _comparison_caveats(result))
    lines.append("")
    return "\n".join(lines)


def to_html(result: Mapping[str, Any]) -> str:
    markdown = to_comparison_markdown(result) if is_comparison(result) else to_markdown(result)
    title = _title(result)
    body = _markdown_to_html(markdown)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         margin: 2rem auto; max-width: 60rem; padding: 0 1rem; line-height: 1.5; }}
  h1 {{ font-size: 1.6rem; border-bottom: 2px solid currentColor; padding-bottom: .3rem; }}
  h2 {{ font-size: 1.2rem; margin-top: 2rem; }}
  table {{ border-collapse: collapse; margin: 1rem 0; width: 100%; font-size: .92rem; }}
  th, td {{ border: 1px solid #8888; padding: .35rem .6rem; text-align: left; }}
  th {{ background: #8881; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .9em; }}
  footer {{ margin-top: 3rem; font-size: .8rem; opacity: .75; }}
</style>
</head>
<body>
{body}
<footer>Produced by Jevkit Bench. Self-contained: no scripts, no external assets, no network access.</footer>
</body>
</html>
"""


def write_reports(
    result: Mapping[str, Any],
    directory: str,
    *,
    formats: Sequence[str] = ("json", "markdown", "html", "csv"),
    stem: str = "report",
) -> dict[str, str]:
    os.makedirs(directory, exist_ok=True)
    if is_comparison(result):
        markdown_writer, csv_writer = to_comparison_markdown, to_comparison_csv
    else:
        markdown_writer, csv_writer = to_markdown, to_csv
    writers = {
        "json": (".json", to_json),
        "markdown": (".md", markdown_writer),
        "md": (".md", markdown_writer),
        "html": (".html", to_html),
        "csv": (".csv", csv_writer),
    }
    written: dict[str, str] = {}
    for fmt in formats:
        if fmt not in writers:
            raise ValueError(f"unsupported report format {fmt!r}; choose from {sorted(writers)}")
        suffix, writer = writers[fmt]
        path = os.path.join(directory, stem + suffix)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(writer(result))
        written[fmt] = path
    return written


# -- helpers --------------------------------------------------------------
def _title(result: Mapping[str, Any]) -> str:
    dataset = (_shared(result, "dataset") or {}).get("id", "local")
    if is_comparison(result):
        return f"Jevkit Bench comparison: {len(result.get('results') or {})} models on {dataset}"
    model = result.get("model", {})
    return f"Jevkit Bench report: {model.get('name', 'unknown')} on {dataset}"


def _shared(result: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """A field every compared model shares (dataset, runtime), read from the first.

    The models genuinely were scored on one dataset - ``compare`` loads it once -
    so the report should not imply each row might have used a different one.
    """

    results = result.get("results") or {}
    for model_result in results.values():
        value = model_result.get(key)
        if isinstance(value, Mapping):
            return value
    return result.get(key) or {}


def _licence_lines(result: Mapping[str, Any]) -> list[str]:
    """The data-licence section, identical in a single run and in a comparison."""

    licence = result.get("licence") or {}
    if not licence:
        return []
    return [
        "## Data licence",
        "",
        f"- Status: {licence.get('status', 'unknown')}",
        f"- Licence: {', '.join(licence.get('spdx') or []) or 'not recorded'}",
        f"- Redistribution: {licence.get('redistribution', 'unknown')}",
        f"- Source: {licence.get('source') or 'not recorded'}"
        + (f" at `{str(licence.get('revision'))[:12]}`" if licence.get("revision") else ""),
        f"- {licence.get('notice', '')}",
        "",
    ]


def _comparison_caveats(result: Mapping[str, Any]) -> list[str]:
    """Per-model caveats, deduplicated, plus what a comparison cannot say."""

    notes: list[str] = [COMPARISON_CAVEAT]
    for model_result in (result.get("results") or {}).values():
        for note in _caveats(model_result):
            if note not in notes:
                notes.append(note)
    return notes
def _caveats(result: Mapping[str, Any]) -> list[str]:
    notes: list[str] = []
    model = result.get("model", {})
    if model.get("kind") == "baseline":
        notes.append(
            "This run is a baseline, not a Jevkit measurement: it exists so a model has something "
            "to beat."
        )
    if model.get("name") == "local-jev" and model.get("kind") == "remote":
        notes.append(
            "Jevkit was measured through its HTTP adapter. If the deployment served the "
            "reference hashing encoder rather than UltraBERT, these numbers are not comparable "
            "to published Jevkit results."
        )
    coverage = result.get("headline", {}).get("coverage")
    # 'coverage or 1.0' would treat a model that abstained on *everything* as
    # having full coverage, because 0.0 is falsy - the worst case silently skipped
    if coverage is not None and coverage < 1.0:
        notes.append(
            "The model abstained on part of the test set. Accuracy counts those as incorrect; "
            "selective_accuracy and selective_macro_f1 cover answered requests only."
        )
    licence = result.get("licence") or {}
    if licence.get("status") == "unknown":
        notes.append(
            "The data licence was not reviewed for this run: the file was supplied by the "
            "operator, so nothing here says whether its examples may be published or "
            "redistributed."
        )
    elif licence.get("redistribution") == "restricted":
        notes.append(
            "The corpus carries per-source licence terms; results are reportable, the examples "
            "are not redistributable."
        )
    elif licence.get("redistribution") == "permitted-share-alike":
        notes.append(
            "The corpus is share-alike: a published report or derived suite inherits that licence."
        )
    if not result.get("dataset", {}).get("training_examples"):
        notes.append(
            "No training split was supplied, so no fitting was done; adapters that require "
            "training either raise or fall back to their unfitted behaviour."
        )
    notes.append(
        "Point estimates are not superiority claims: SPECS.md §10.2 requires repeated runs and "
        "paired confidence intervals on untouched data before any claim of improvement."
    )
    return notes


def _markdown_to_html(markdown: str) -> str:
    """A minimal renderer for the Markdown this module produces."""

    out: list[str] = []
    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("| "):
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if not all(set(cell) <= {"-", " "} for cell in cells):
                    rows.append(cells)
                index += 1
            out.append("<table>")
            for position, row in enumerate(rows):
                tag = "th" if position == 0 else "td"
                out.append(
                    "<tr>" + "".join(f"<{tag}>{_inline(cell)}</{tag}>" for cell in row) + "</tr>"
                )
            out.append("</table>")
            continue
        if line.startswith("#"):
            depth = len(line) - len(line.lstrip("#"))
            text = line[depth:].strip()
            out.append(f"<h{min(depth, 4)}>{_inline(text)}</h{min(depth, 4)}>")
        elif line.startswith("- "):
            items: list[str] = []
            while index < len(lines) and lines[index].startswith("- "):
                items.append(f"<li>{_inline(lines[index][2:])}</li>")
                index += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
        index += 1
    return "\n".join(out)


def _inline(text: str) -> str:
    escaped = html.escape(text)
    parts = escaped.split("`")
    rendered = []
    for position, part in enumerate(parts):
        if position % 2 == 1:
            rendered.append(f"<code>{part}</code>")
        else:
            rendered.append(_bold(part))
    return "".join(rendered)


def _bold(text: str) -> str:
    pieces = text.split("**")
    return "".join(
        f"<strong>{piece}</strong>" if position % 2 == 1 else piece
        for position, piece in enumerate(pieces)
    )


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _percent(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"{float(value) * 100:.1f}%"


def _status(value: Any, target: str) -> str:
    if value is None:
        return "not measured"
    if target.startswith(">="):
        threshold = float(target.split()[1])
        return "MET" if float(value) >= threshold else "NOT MET"
    if target.startswith("<="):
        threshold = float(target.split()[1])
        return "MET" if float(value) <= threshold else "NOT MET"
    if target.startswith("="):
        threshold = float(target.split()[1])
        return "MET" if abs(float(value) - threshold) < 1e-9 else "NOT MET"
    return "unknown target"


def _json_default(value: Any) -> Any:
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)
