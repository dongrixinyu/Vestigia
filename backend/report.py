"""Self-contained, print-friendly HTML report generator for Vestigia jobs."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any

from backend.config import PROMPT_CATALOG_META


def _e(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _fmt_time(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    except Exception:
        return iso


def _render_metric_table(
    title: str,
    subtitle: str,
    prediction: dict[str, Any],
    accent_color: str,
) -> str:
    matches: list[dict[str, Any]] = list(prediction.get("matches") or [])
    if not matches:
        return ""

    rows_html: list[str] = []
    for match in matches:
        rank = int(match.get("rank", 0))
        model = str(match.get("model", ""))
        distance = float(match.get("distance", 0.0))
        prob = float(match.get("probability", 0.0))
        width = max(prob * 100.0, 1.5)
        is_top = rank == 1

        feature_chips = []
        for feat in match.get("feature_matches") or []:
            pid = str(feat.get("prompt_id", ""))
            label = PROMPT_CATALOG_META.get(pid, {}).get("title", pid)
            fdist = float(feat.get("distance", 0.0))
            feature_chips.append(
                f'<span class="chip">{_e(label)}: <strong>{fdist:.4f}</strong></span>'
            )

        row_class = ' class="top-row"' if is_top else ""
        rows_html.append(
            f"""
            <tr{row_class}>
              <td class="rank-cell"><span class="rank-badge {'rank-top' if is_top else ''}">{rank}</span></td>
              <td class="mono model-cell">{_e(model)}</td>
              <td class="mono num-cell">{distance:.4f}</td>
              <td class="prob-cell">
                <div class="prob-wrap">
                  <div class="bar-track">
                    <div class="bar-fill" style="width:{min(width, 100):.2f}%;background:{accent_color};"></div>
                  </div>
                  <span class="mono prob-text">{_fmt_pct(prob)}</span>
                </div>
              </td>
              <td class="chips-cell">{''.join(feature_chips)}</td>
            </tr>
            """
        )

    return f"""
    <section class="card">
      <div class="section-header">
        <div>
          <h2>{_e(title)}</h2>
          <p class="muted">{_e(subtitle)}</p>
        </div>
        <span class="badge mono">T = {_e(prediction.get('softmax_temperature', 0.1))}</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="width:56px;">排名</th>
              <th>参考模型</th>
              <th style="width:100px;">平均距离</th>
              <th style="width:220px;">相对匹配概率</th>
              <th>逐探针距离明细</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>
    """


def _render_probe_cards(job: dict[str, Any]) -> str:
    probe_distributions: dict[str, Any] = job.get("probe_distributions") or {}
    if not probe_distributions:
        return ""

    cards: list[str] = []
    for key, record in probe_distributions.items():
        is_custom = bool(record.get("is_custom"))
        default_title = PROMPT_CATALOG_META.get(key, {}).get("title", key)
        title = str(record.get("title") or default_title)
        sample_count = int(record.get("sample_count", 0))
        stability = record.get("stability")
        extraction_mode = record.get("extraction_mode")
        custom_prompt = record.get("prompt")

        stability_badge = ""
        if isinstance(stability, dict):
            reliable = bool(stability.get("reliable", False))
            tv_p95 = float(stability.get("tv_p95", 0.0))
            cls = "badge-ok" if reliable else "badge-warn"
            status_text = "稳定" if reliable else "波动偏大"
            stability_badge = (
                f'<span class="badge {cls}">TVD P95: {tv_p95:.3f} ({status_text})</span>'
            )

        type_badge = (
            '<span class="badge badge-custom">自定义探针</span>'
            if is_custom
            else '<span class="badge badge-builtin">内置探针</span>'
        )

        dist: dict[str, float] = record.get("distribution") or {}
        sorted_items = sorted(dist.items(), key=lambda item: (-float(item[1]), str(item[0])))
        bar_color = "linear-gradient(90deg,#8b5cf6,#d946ef)" if is_custom else "linear-gradient(90deg,#06b6d4,#3b82f6)"

        dist_rows = []
        for val, prob in sorted_items[:12]:
            pct = float(prob) * 100.0
            dist_rows.append(
                f"""
                <div class="dist-item">
                  <div class="dist-meta">
                    <span class="mono dist-val">{_e(val)}</span>
                    <span class="mono dist-pct">{pct:.1f}%</span>
                  </div>
                  <div class="bar-track bar-thin">
                    <div class="bar-fill" style="width:{max(pct, 1.5):.2f}%;background:{bar_color};"></div>
                  </div>
                </div>
                """
            )
        if len(sorted_items) > 12:
            dist_rows.append(
                f'<div class="muted" style="font-size:11px;margin-top:6px;">其余 {len(sorted_items) - 12} 个低频输出项已省略</div>'
            )

        prompt_block = ""
        if is_custom and custom_prompt:
            prompt_block = f'<div class="prompt-box"><strong>Prompt：</strong>{_e(custom_prompt)}</div>'

        raw_values: list[str] = list(record.get("values") or [])
        values_preview = ", ".join(str(v) for v in raw_values[:40])
        if len(raw_values) > 40:
            values_preview += f" ...（共 {len(raw_values)} 条）"

        subtitle = (
            f"{extraction_mode} · n={sample_count}"
            if is_custom and extraction_mode
            else f"{key} · n={sample_count}"
        )

        cards.append(
            f"""
            <div class="probe-card {'probe-custom' if is_custom else ''}">
              <div class="probe-head">
                <div>
                  <div class="probe-title">{_e(title)} {type_badge}</div>
                  <div class="muted mono" style="font-size:11px;margin-top:2px;">{_e(subtitle)}</div>
                </div>
                {stability_badge}
              </div>
              {prompt_block}
              <div class="dist-list">{''.join(dist_rows)}</div>
              <details class="raw-details">
                <summary>查看原始采样值序列 ({len(raw_values)} 条)</summary>
                <div class="raw-values mono">{_e(values_preview)}</div>
              </details>
            </div>
            """
        )

    return f"""
    <section class="card">
      <div class="section-header">
        <div>
          <h2>各探针实测行为分布</h2>
          <p class="muted">展示本次采样在内置探针与自定义探针上观测到的经验输出分布及重采样稳定性</p>
        </div>
      </div>
      <div class="probe-grid">
        {''.join(cards)}
      </div>
    </section>
    """


def render_job_html_report(job: dict[str, Any], *, username: str) -> str:
    """Render one identification job as a standalone HTML report."""
    generated_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    result = job.get("result")
    predictions = (result or {}).get("predictions") or {}
    tvd_pred = predictions.get("total_variation")
    jsd_pred = predictions.get("jensen_shannon")
    primary_metric = (result or {}).get("primary_distance_type") or job.get(
        "distance_type", "total_variation"
    )
    primary_pred = predictions.get(primary_metric) or tvd_pred or jsd_pred
    primary_matches = (primary_pred or {}).get("matches") or []
    top_match = primary_matches[0] if primary_matches else None
    second_match = primary_matches[1] if len(primary_matches) > 1 else None

    # Consistency check between TVD and JSD
    tvd_top = (tvd_pred.get("matches") or [None])[0] if tvd_pred else None
    jsd_top = (jsd_pred.get("matches") or [None])[0] if jsd_pred else None
    consistency_html = ""
    if tvd_top and jsd_top:
        if tvd_top["model"] == jsd_top["model"]:
            consistency_html = (
                f'<div class="notice notice-ok"><strong>双指标一致性校验通过：</strong>'
                f'TVD（{_fmt_pct(tvd_top["probability"])}）与 JSD（{_fmt_pct(jsd_top["probability"])}）'
                f'均将 <code class="mono">{_e(tvd_top["model"])}</code> 排在第 1 位，归属结论较稳健。</div>'
            )
        else:
            consistency_html = (
                f'<div class="notice notice-warn"><strong>双指标排序存在差异：</strong>'
                f'TVD 第 1 名为 <code class="mono">{_e(tvd_top["model"])}</code>（{_fmt_pct(tvd_top["probability"])}），'
                f'JSD 第 1 名为 <code class="mono">{_e(jsd_top["model"])}</code>（{_fmt_pct(jsd_top["probability"])}）。'
                f'建议结合下方逐探针距离明细排查低频输出差异或适当提高采样次数。</div>'
            )

    if top_match:
        gap_text = ""
        if second_match:
            gap = max(0.0, float(top_match["probability"]) - float(second_match["probability"]))
            gap_text = f"领先第 2 名 ({_e(second_match['model'])}) +{_fmt_pct(gap)}"
        summary_html = f"""
        <section class="summary-banner">
          <div>
            <div class="eyebrow">TOP-1 最可能归属的底层模型（主指标：{_e(primary_metric)}）</div>
            <div class="top-model mono">{_e(top_match['model'])}</div>
            <div class="summary-meta">
              <span>待测声明名：<strong class="mono">{_e(job.get('model_name'))}</strong></span>
              <span>平均距离：<strong class="mono">{float(top_match['distance']):.4f}</strong></span>
              {f'<span>{gap_text}</span>' if gap_text else ''}
            </div>
          </div>
          <div class="summary-score">
            <div class="score-label">相对匹配概率</div>
            <div class="score-value">{_fmt_pct(float(top_match['probability']))}</div>
          </div>
        </section>
        {consistency_html}
        """
    elif job.get("status") == "failed":
        summary_html = f"""
        <section class="notice notice-err">
          <strong>检测任务执行失败：</strong>
          <div class="mono" style="margin-top:6px;">{_e(job.get('error_message') or '未知错误')}</div>
        </section>
        """
    else:
        summary_html = f"""
        <section class="notice notice-custom">
          <strong>自定义探针行为分布报告：</strong>
          本次任务（<code class="mono">{_e(job.get('model_name'))}</code>）仅运行了自定义探针，未执行内置参考库模型归属排行；下方展示各自定义探针的实测分布与稳定性指标。
        </section>
        """

    req_params = job.get("request_params")
    req_params_json = (
        json.dumps(req_params, ensure_ascii=False, indent=2)
        if isinstance(req_params, dict)
        else "（使用默认参数预设）"
    )

    tvd_section = (
        _render_metric_table(
            "候选模型概率排行 · TVD 视角 (Total Variation Distance)",
            "衡量概率频率的绝对偏差总量，直观反映常见输出频率接近程度",
            tvd_pred,
            "linear-gradient(90deg,#06b6d4,#3b82f6)",
        )
        if tvd_pred
        else ""
    )
    jsd_section = (
        _render_metric_table(
            "候选模型概率排行 · JSD 视角 (Jensen–Shannon Distance)",
            "基于 KL 散度的信息结构距离，对罕见输出和独有类别更敏感",
            jsd_pred,
            "linear-gradient(90deg,#6366f1,#a855f7)",
        )
        if jsd_pred
        else ""
    )
    probes_section = _render_probe_cards(job)

    title_text = f"Vestigia 模型行为指纹检测报告 - {job.get('model_name', 'unknown')}"

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{_e(title_text)}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --cyan: #0891b2;
      --blue: #2563eb;
      --violet: #7c3aed;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 18px 48px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB",
        "Microsoft YaHei", "Segoe UI", sans-serif;
      line-height: 1.55;
    }}
    .container {{ max-width: 1040px; margin: 0 auto; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    .muted {{ color: var(--muted); font-size: 13px; margin: 4px 0 0; }}
    .header {{
      background: linear-gradient(135deg, #0a0f1a 0%, #111c33 55%, #1e1538 100%);
      color: #f8fafc;
      border-radius: 18px;
      padding: 28px 32px;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      flex-wrap: wrap;
      gap: 16px;
      margin-bottom: 20px;
      box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
    }}
    .brand {{
      font-size: 26px;
      font-weight: 800;
      letter-spacing: 0.5px;
      background: linear-gradient(90deg, #22d3ee, #60a5fa, #a78bfa);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    .brand-sub {{ font-size: 12px; color: #cbd5e1; letter-spacing: 1.5px; margin-top: 2px; }}
    .header-meta {{ text-align: right; font-size: 12px; color: #cbd5e1; }}
    .header-meta div {{ margin-bottom: 3px; }}
    .summary-banner {{
      background: linear-gradient(135deg, #ecfeff 0%, #eff6ff 55%, #f5f3ff 100%);
      border: 1px solid #bae6fd;
      border-radius: 16px;
      padding: 24px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 20px;
      margin-bottom: 16px;
    }}
    .eyebrow {{
      font-size: 11px;
      font-weight: 700;
      color: var(--cyan);
      letter-spacing: 0.6px;
      margin-bottom: 6px;
    }}
    .top-model {{ font-size: 28px; font-weight: 800; color: #0f172a; }}
    .summary-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      margin-top: 8px;
      font-size: 13px;
      color: #475569;
    }}
    .summary-score {{ text-align: right; }}
    .score-label {{ font-size: 12px; color: #475569; }}
    .score-value {{
      font-size: 40px;
      font-weight: 800;
      background: linear-gradient(90deg, #0891b2, #2563eb, #7c3aed);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      line-height: 1.1;
    }}
    .notice {{
      border-radius: 12px;
      padding: 13px 16px;
      font-size: 13px;
      margin-bottom: 18px;
    }}
    .notice-ok {{ background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; }}
    .notice-warn {{ background: #fffbeb; border: 1px solid #fde68a; color: #92400e; }}
    .notice-err {{ background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; }}
    .notice-custom {{ background: #f5f3ff; border: 1px solid #ddd6fe; color: #5b21b6; }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px 24px;
      margin-bottom: 18px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }}
    .section-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      margin-bottom: 16px;
    }}
    h2 {{ margin: 0; font-size: 17px; color: var(--text); }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px;
    }}
    .meta-item {{
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .meta-label {{ font-size: 11px; color: var(--muted); margin-bottom: 3px; }}
    .meta-val {{ font-size: 13px; font-weight: 600; word-break: break-all; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th {{
      text-align: left;
      font-size: 12px;
      color: var(--muted);
      font-weight: 600;
      padding: 10px 10px;
      border-bottom: 2px solid #e2e8f0;
    }}
    td {{
      padding: 11px 10px;
      border-bottom: 1px solid #f1f5f9;
      vertical-align: middle;
    }}
    tr.top-row td {{ background: #f0f9ff; }}
    .rank-badge {{
      display: inline-flex;
      width: 24px;
      height: 24px;
      align-items: center;
      justify-content: center;
      border-radius: 7px;
      background: #e2e8f0;
      color: #334155;
      font-size: 12px;
      font-weight: 700;
    }}
    .rank-top {{
      background: linear-gradient(135deg, #06b6d4, #7c3aed);
      color: #ffffff;
    }}
    .model-cell {{ font-weight: 600; }}
    .prob-wrap {{ display: flex; align-items: center; gap: 10px; }}
    .bar-track {{
      flex: 1;
      height: 8px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-thin {{ height: 6px; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .prob-text {{ width: 58px; text-align: right; font-weight: 700; font-size: 12px; }}
    .chips-cell {{ display: flex; flex-wrap: wrap; gap: 5px; }}
    .chip {{
      display: inline-block;
      background: #f1f5f9;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 2px 7px;
      font-size: 11px;
      color: #334155;
    }}
    .probe-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 14px;
    }}
    .probe-card {{
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 15px 16px;
      background: #f8fafc;
    }}
    .probe-custom {{
      border-color: #ddd6fe;
      background: #faf5ff;
    }}
    .probe-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
      margin-bottom: 10px;
    }}
    .probe-title {{ font-size: 14px; font-weight: 700; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
    .badge {{
      display: inline-block;
      border-radius: 999px;
      padding: 2px 8px;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid #cbd5e1;
      background: #f1f5f9;
      color: #334155;
    }}
    .badge-ok {{ background: #ecfdf5; border-color: #6ee7b7; color: #047857; }}
    .badge-warn {{ background: #fffbeb; border-color: #fcd34d; color: #b45309; }}
    .badge-builtin {{ background: #ecfeff; border-color: #a5f3fc; color: #0e7490; }}
    .badge-custom {{ background: #f3e8ff; border-color: #d8b4fe; color: #6d28d9; }}
    .prompt-box {{
      font-size: 12px;
      color: #475569;
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 8px 10px;
      margin-bottom: 10px;
      word-break: break-word;
    }}
    .dist-list {{ display: flex; flex-direction: column; gap: 8px; }}
    .dist-meta {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 2px; }}
    .dist-val {{ font-weight: 600; color: #1e293b; }}
    .dist-pct {{ color: #475569; }}
    .raw-details {{ margin-top: 10px; font-size: 11px; color: var(--muted); }}
    .raw-details summary {{ cursor: pointer; }}
    .raw-values {{
      margin-top: 6px;
      padding: 8px;
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      word-break: break-all;
      color: #334155;
    }}
    pre.params-block {{
      margin: 10px 0 0;
      padding: 12px;
      border-radius: 10px;
      background: #0f172a;
      color: #e2e8f0;
      font-size: 12px;
      overflow-x: auto;
    }}
    .footer {{
      margin-top: 22px;
      padding-top: 14px;
      border-top: 1px solid #e2e8f0;
      font-size: 12px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }}
    @media print {{
      body {{ background: #ffffff; padding: 0; }}
      .card, .probe-card {{ box-shadow: none; break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="header">
      <div>
        <div class="brand">Vestigia</div>
        <div class="brand-sub">LLM BEHAVIORAL FINGERPRINT REPORT</div>
      </div>
      <div class="header-meta">
        <div>报告编号：<span class="mono">{_e(job.get('id'))}</span></div>
        <div>操作用户：<strong>{_e(username)}</strong></div>
        <div>生成时间：{_e(generated_at)}</div>
      </div>
    </header>

    {summary_html}

    <section class="card">
      <div class="section-header">
        <div>
          <h2>实验配置与元信息</h2>
          <p class="muted">记录本次检测的受控实验条件；所有用户 API Key 仅在内存使用，绝不包含在报告中</p>
        </div>
        <span class="badge">{_e('离线模式' if job.get('mode') == 'offline' else '在线实时采样')}</span>
      </div>
      <div class="meta-grid">
        <div class="meta-item">
          <div class="meta-label">待测模型声明名</div>
          <div class="meta-val mono">{_e(job.get('model_name'))}</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">目标接口 (Base URL)</div>
          <div class="meta-val mono">{_e(job.get('base_url'))}</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">接口协议</div>
          <div class="meta-val mono">{_e(job.get('provider'))}</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">请求参数预设</div>
          <div class="meta-val mono">{_e(job.get('request_param_preset'))}</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">每探针采样次数</div>
          <div class="meta-val mono">{_e(job.get('sample_count'))}</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">完成时间</div>
          <div class="meta-val">{_e(_fmt_time(job.get('finished_at') or job.get('created_at')))}</div>
        </div>
      </div>
      <details class="raw-details" style="margin-top:12px;">
        <summary>展开查看本次实际生效的 request_params 配置</summary>
        <pre class="params-block mono">{_e(req_params_json)}</pre>
      </details>
    </section>

    {tvd_section}
    {jsd_section}
    {probes_section}

    <footer class="footer">
      <div>方法说明：相对匹配概率由多探针平均分布距离经 Softmax 归一化得出，代表相对相似度分数，并非绝对校准概率。</div>
      <div>Generated by Vestigia · 隐私安全：不包含任何 API Key</div>
    </footer>
  </div>
</body>
</html>
"""
