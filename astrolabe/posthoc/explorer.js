(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const snapshot = JSON.parse($("snapshot").textContent);
  const viewer = window.createStructureViewer($("space"));
  const pageSize = 50;
  const labels = new Map(Object.entries({
    completed: "已完成", geometry_completed: "坐标分析完成", unknown: "未知",
    running: "运行中", pending: "等待中", failed: "失败", error: "错误",
    cancelled: "已取消", interrupted: "已中断"
  }));
  let runs = [], current = null, comparison = null, selected = "", metric = "";
  let cursor = -1, page = 0, request = 0, rendering = 0, refreshing = false;
  let diagnostic = false, selecting = false, stale = false, reportsOnly = false, monitoring = false;

  const node = (tag, value, css) => {
    const element = document.createElement(tag);
    if (value != null) element.textContent = value;
    if (css) element.className = css;
    return element;
  };
  function message(id, text) {
    $(id).textContent = text;
    $(id).hidden = !text;
  }
  function options(id, entries, value) {
    const select = $(id);
    select.replaceChildren(...entries.map(([key, label]) => new Option(label, key)));
    if (entries.some(([key]) => value === key)) select.value = value;
    select.disabled = !entries.length || (entries.length === 1 && entries[0][0] === "");
  }
  function selectable(element, handler) {
    element.tabIndex = 0;
    element.onclick = handler;
    element.onkeydown = event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        handler();
      }
    };
  }
  async function api(endpoint) {
    const response = await fetch("api/" + endpoint, {cache: "no-store"});
    const data = await response.json();
    if (!response.ok) throw Error(data.error || response.statusText);
    return data;
  }
  const title = r => "#" + r.source + " · " + r.batch + " / " + r.name;
  const fmt = (v, unit = "") => Number.isFinite(v) ? Number(v.toPrecision(6)) + unit : "—";
  const decision = p => p?.accepted == null ? "—" : p.accepted ? "接受" : "拒绝";
  const finished = r => ["completed", "geometry_completed"].includes(r.status);
  function state(r) {
    const color = finished(r) ? "ok" : ["running","pending"].includes(r.status) ? "busy" : "bad";
    const span = node("span", labels.get(r.status) || r.status, "state " + color);
    span.title = r.status;
    return span;
  }
  function visibleRuns() {
    const find = $("search").value.toLowerCase().trim();
    const order = $("order").value, status = $("status").value;
    const list = runs.filter(r => (!status || status === r.status) &&
      (title(r) + " " + r.input).toLowerCase().includes(find));
    if (order === "date") list.sort((a, b) => b.updated - a.updated);
    if (order === "count") list.sort((a, b) => b.rows - a.rows);
    if (order === "asc" || order === "desc") {
      list.sort((a, b) => {
        const x = a.latest[metric], y = b.latest[metric];
        if (!Number.isFinite(x) || !Number.isFinite(y)) return Number.isFinite(y) - Number.isFinite(x);
        return order === "asc" ? x - y : y - x;
      });
    }
    return list;
  }
  function sidebar(list) {
    $("runCount").textContent = list.length + " / " + runs.length;
    $("runs").replaceChildren();
    let last;
    for (const run of list) {
      const group = "#" + run.source + " · " + run.batch;
      if (group !== last) {
        const heading = node("div", group, "group");
        heading.title = run.input;
        $("runs").append(heading);
        last = group;
      }
      const button = node("button", null, "run");
      button.dataset.id = run.id;
      button.title = title(run) + " · " + run.input;
      button.setAttribute("aria-current", selected === run.id);
      const line = node("div", null, "section-title");
      line.append(node("b", run.name), state(run));
      const score = run.latest[metric];
      const detail = node("small", run.rows + " 条" +
        (run.last_step == null ? "" : " · Step " + run.last_step) +
        (Number.isFinite(score) ? " · " + fmt(score) : ""));
      if (Number.isFinite(score)) detail.title = metric + " = " + score;
      button.append(line, detail);
      button.onclick = () => { tab(false); select(run.id); };
      $("runs").append(button);
    }
    $("order").title = "按末行 " + (metric || "当前指标") + " 排序，缺失值排在末尾";
  }
  function showWorkspace() {
    $("empty").hidden = diagnostic || !!selected;
    $("workspace").hidden = diagnostic || !current || current.id !== selected;
    $("diagnostics").hidden = !diagnostic;
  }
  function tab(show) {
    diagnostic = show;
    $("dataTab").setAttribute("aria-pressed", !show);
    $("perfTab").setAttribute("aria-pressed", show);
    showWorkspace();
    if (show) diagnostics(true);
  }
  function load(record, previous) {
    if (!record) return null;
    if (previous?.id === record.id && previous.revision === record.revision) return previous;
    return snapshot ? record : api("run/" + record.id);
  }
  function comparisonOptions() {
    options("compare", [["", "不对比"], ...runs.filter(r => r.id !== current?.id && r.rows)
      .map(r => [r.id, title(r)])], comparison?.id || "");
  }
  function outdated(reason) {
    stale = true;
    message("notice", reason + "。详情未更新，请刷新。");
    document.body.classList.remove("live");
    $("transport").textContent = "刷新失败";
  }
  async function select(id, other) {
    const token = ++request;
    const item = runs.find(r => r.id === id);
    const same = current?.id === id;
    selected = item?.id || "";
    sidebar(visibleRuns());
    if (!item) {
      current = comparison = null;
      selecting = false;
      showWorkspace();
      flushReload();
      return true;
    }
    showWorkspace();
    selecting = true;
    $("compare").value = comparison?.id || "";
    $("compare").disabled = true;
    const requestedId = other ?? (same ? comparison?.id : "");
    const pendingComparison = runs.find(r => r.id === requestedId && r.id !== id && r.rows);
    try {
      const [a, b] = await Promise.all([load(item, current), load(pendingComparison, comparison)]);
      if (token !== request) return false;
      if (a.revision !== item.revision || b?.revision !== pendingComparison?.revision) {
        throw Error("目录与详情的版本不同");
      }
      const changed = a !== current || b !== comparison;
      const follow = !same || cursor === current.history.length - 1;
      current = a;
      comparison = b;
      showWorkspace();
      if (!changed) return true;
      $("batch").textContent = "#" + a.source + "  /  " + a.input + "  /  " + a.batch;
      $("runTitle").textContent = a.name;
      $("runState").replaceChildren(state(a));
      const keys = [...new Set(a.history.flatMap(p => Object.keys(p.metrics)))];
      metric = [metric, "weighted_score", "ca_allowed_min_dist"].find(k => keys.includes(k)) || keys[0] || "";
      options("metric", keys.map(k => [k, k]), metric);
      sidebar(visibleRuns());
      $("files").replaceChildren(...a.artifacts.map(file => {
        const link = node("a", file.label);
        download(link, a.id, file);
        return link;
      }));
      $("artifacts").hidden = !a.artifacts.length;
      download($("csv"), a.id, a.artifacts.find(f => f.kind === "scores"));
      const oldPoint = cursor;
      showPoint(follow ? a.history.length - 1 : Math.min(oldPoint, a.history.length - 1));
      return true;
    } catch (error) {
      if (token === request) outdated("未能更新轨迹：" + error.message);
      return false;
    } finally {
      if (token === request) {
        selecting = false;
        comparisonOptions();
        flushReload();
      }
    }
  }
  function filter() {
    const list = visibleRuns();
    if (!list.some(r => r.id === selected)) select(list[0]?.id);
    else sidebar(list);
  }
  let reloadPending = false;
  function flushReload() {
    if (!reloadPending || refreshing || selecting || observing) return;
    reloadPending = false;
    refresh(true);
  }
  async function refresh(manual = false) {
    if (refreshing || selecting || (reportsOnly && !monitoring && !manual)) return;
    refreshing = true;
    try {
      const data = snapshot || await api("overview");
      if (data.schema !== "astrolabe.explorer/1") throw Error("不支持的数据格式");
      reportsOnly = !!data.profiles_only;
      monitoring = data.monitoring;
      if (reportsOnly) {
        document.body.classList.add("profiles-only");
        $("devicePanel").hidden = !monitoring;
        $("reportHint").textContent = monitoring
          ? "设备读数自动更新。点击刷新重读已保存的报告。"
          : "仅查看已保存的报告。点击刷新重读文件。";
        diagnostic = true;
        showWorkspace();
      }
      if (selecting) return;
      const changed = stale || !runs.length || runs.length !== data.runs.length ||
        runs.some((r, i) => r.id !== data.runs[i].id || r.revision !== data.runs[i].revision);
      runs = data.runs;
      if (!reportsOnly && (changed || !current || current.id !== selected)) {
        const states = [...new Set(runs.map(r => r.status))];
        options("status", [["", "全部状态"], ...states.map(s => [s, labels.get(s) || s])], $("status").value);
        const summary = [[runs.length, "条轨迹"], [runs.filter(finished).length, "已完成"],
          [runs.reduce((n, r) => n + r.rows, 0), "条评估"]];
        $("counts").replaceChildren(...summary.map(([n, label]) => {
          const span = node("span", label);
          span.prepend(node("b", n));
          return span;
        }));
        $("issue").textContent = runs.filter(r => !finished(r)).length || "";
        const list = visibleRuns();
        if (!await select(list.find(r => r.id === selected)?.id || list[0]?.id)) return;
      }
      stale = false;
      message("notice", "");
      const mode = reportsOnly && !monitoring ? "手动刷新" : "实时";
      $("transport").textContent = snapshot ? "离线快照" : mode + " · " + new Date().toLocaleTimeString();
      document.body.classList.toggle("live", !snapshot);
      if (diagnostic) await diagnostics(manual);
    } catch (error) {
      outdated("目录刷新失败：" + error.message);
    } finally {
      refreshing = false;
      flushReload();
    }
  }

  function svg(tag, attrs = {}, value) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (value != null) el.textContent = value;
    return el;
  }
  function curve() {
    const primary = current.history;
    const point = primary[cursor];
    const series = [[current, "#00776f"]];
    if (comparison) series.push([comparison, "#be6b28"]);
    const notes = current.warnings.slice();
    if (comparison) notes.push(...comparison.warnings.map(w => title(comparison) + ": " + w));
    $("currentValue").textContent = fmt(point?.metrics[metric]);
    $("currentValue").title = String(point?.metrics[metric] ?? "");
    $("currentStep").textContent = point ? "Step " + point.step : "";
    $("decision").textContent = decision(point);
    $("columnMetric").textContent = metric || "分数";
    $("legend").replaceChildren();
    $("plot").replaceChildren();
    const length = Math.max(...series.map(([run]) => run.history.length));
    $("plot").classList.toggle("single", length <= 1);
    const stack = $(length <= 1 ? "curve" : "viewer").parentElement;
    if ($("point").parentElement !== stack) stack.append($("point"));
    let low = Infinity, high = -Infinity;
    for (const [run, color] of series) {
      let count = 0;
      for (const p of run.history) {
        const value = p.metrics[metric];
        if (Number.isFinite(value)) {
          low = Math.min(low, value);
          high = Math.max(high, value);
          count++;
        }
      }
      if (!count && run === comparison) notes.push("对比轨迹没有此指标，不补零、不插值。");
      const label = node("span", title(run));
      const swatch = node("i");
      swatch.style.background = color;
      label.prepend(swatch);
      $("legend").append(label);
    }
    message("runWarning", notes.join(" · "));
    if (!Number.isFinite(low)) {
      $("plot").append(node("div", "没有可显示的评分记录", "empty"));
      return;
    }
    if (length === 1 && !comparison) {
      $("plot").append(node("p", "只有一次评估，暂无趋势可比较。", "dim"));
      $("legend").replaceChildren();
      return;
    }
    const pad = high > low ? (high - low) / 10 : (Math.abs(high) || 1) / 10;
    low -= pad;
    high += pad;
    const graph = svg("svg", {viewBox:"0 0 480 211", "aria-label":metric + "，按评估记录顺序"});
    const x = i => length === 1 ? 264 : 73 + i * 384 / (length - 1);
    const y = val => 170 - (val - low) / (high - low) * 150;
    for (let i = 0; i < 5; i++) {
      const value = low + (high - low) * i / 4;
      graph.append(svg("line", {x1:73, x2:457, y1:y(value), y2:y(value),
        stroke:"#dce6e6", "stroke-dasharray":"4,4"}));
      graph.append(svg("text", {x:66, y:y(value) + 4, "text-anchor":"end"}, +value.toPrecision(4)));
    }
    const ticks = Math.min(6, length);
    for (let i = 0; i < ticks; i++) {
      const index = Math.round(i * (length - 1) / Math.max(1, ticks - 1));
      const label = comparison ? "#" + (index + 1) : "S" + primary[index].step;
      graph.append(svg("text", {x:x(index), y:193, "text-anchor":"middle"}, label));
    }
    if (point) graph.append(svg("line", {x1:x(cursor),x2:x(cursor),y1:13,y2:171,stroke:"#7caaa3"}));
    for (const [run, color] of series.reverse()) {
      let draw = "", move = true;
      const marks = [];
      const main = run === current;
      const stride = Math.ceil(run.history.length / 480);
      run.history.forEach((p, i) => {
        const value = p.metrics[metric];
        if (!Number.isFinite(value)) {
          move = true;
          return;
        }
        const cx = x(i), cy = y(value);
        draw += (move ? "M" : "L") + cx + " " + cy;
        const chosen = main && i === cursor;
        if (move || chosen || i % stride === 0 || i === run.history.length - 1) {
          const dot = svg("circle", {cx, cy, r:chosen ? 6 : main ? 4 : 5.5,
            fill:chosen ? color : "white", stroke:color, "stroke-width":2});
          const description = title(run) + " · Step " + p.step + " · 行 " + p.row + " · " + value;
          dot.append(svg("title", {}, description));
          if (main) {
            dot.setAttribute("aria-label", description);
            dot.setAttribute("role", "button");
            selectable(dot, () => showPoint(i));
          }
          marks.push(dot);
        }
        move = false;
      });
      graph.append(svg("path", {d:draw, fill:"none", stroke:color, "stroke-width":2.3,
        "stroke-dasharray":main ? "none" : "5,3"}), ...marks);
    }
    $("plot").append(graph);
    $("legend").append(node("span", comparison ? "横轴：各自的记录序号，非同一样本" : "横轴：按记录顺序标注 Step"));
  }
  function table() {
    const n = current.history.length;
    $("rowCount").textContent = "· " + n;
    $("history").replaceChildren();
    const start = page * pageSize;
    current.history.slice(start, start + pageSize).forEach((point, offset) => {
      const row = node("tr");
      row.setAttribute("aria-selected", start + offset === cursor);
      selectable(row, () => showPoint(start + offset));
      for (const v of [point.row, point.step, point.stage ?? "—", decision(point), fmt(point.metrics[metric])]) {
        row.append(node("td", v));
      }
      $("history").append(row);
    });
    $("pager").hidden = n <= pageSize;
    $("pager").querySelector("span").textContent = (page + 1) + " / " + Math.ceil(n / pageSize);
    $("prev").disabled = page === 0;
    $("next").disabled = start + pageSize >= n;
  }
  function showPoint(index) {
    cursor = index;
    page = Math.floor(Math.max(0, cursor) / pageSize);
    curve();
    table();
    const cell = $("history").querySelector('[aria-selected="true"]');
    if (cell) {
      const wrap = $("tableWrap");
      wrap.scrollTop = cell.getBoundingClientRect().top - wrap.getBoundingClientRect().top +
        wrap.scrollTop - wrap.clientHeight / 2;
    }
    const point = current.history[index];
    $("rowLabel").textContent = point ? "Step " + point.step + " · CSV " + point.row : "无记录";
    $("sequence").replaceChildren();
    $("chains").hidden = !Object.keys(point?.sequences || {}).length;
    for (const [name, seq] of Object.entries(point?.sequences || {})) {
      const para = node("p", seq);
      para.prepend(node("small", name));
      $("sequence").append(para);
    }
    $("scores").hidden = !point;
    $("values").replaceChildren();
    for (const [name, value] of Object.entries(point?.metrics || {})) {
      $("values").append(node("dt", name), node("dd", value));
    }
    const assets = point?.structures || [];
    options("model", assets.map(file => [file.id, file.label]), $("model").value);
    $("model").hidden = assets.length < 2;
    selectModel();
  }

  function download(link, id, file) {
    link.hidden = !file;
    link.removeAttribute("href");
    link.onclick = null;
    if (!file) return;
    link.download = file.label;
    link.href = snapshot ? "#" : "api/file/" + id + "/" + file.id;
    if (snapshot) link.onclick = event => {
      event.preventDefault();
      const content = atob(snapshot.attachments[id][file.id].data);
      const bytes = Uint8Array.from(content, c => c.charCodeAt(0));
      const url = URL.createObjectURL(new Blob([bytes], {type:"application/octet-stream"}));
      const target = node("a");
      target.href = url;
      target.download = file.label;
      target.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    };
  }
  function selectModel() {
    const key = $("model").value;
    const file = current.history[cursor]?.structures.find(f => f.id === key);
    download($("coords"), current.id, file);
    $("reset").disabled = !file;
    const layers = [["", "不叠加"]];
    for (const run of [current, comparison]) {
      if (!run) continue;
      for (const asset of run.artifacts) {
        if (asset.kind === "structure" && asset.id !== key) {
          layers.push([run.id + "/" + asset.id, title(run) + " · " + asset.label]);
        }
      }
    }
    options("overlay", layers, $("overlay").value);
    $("overlayBox").hidden = !file || layers.length === 1;
    showModels();
  }
  async function showModels() {
    const token = ++rendering;
    viewer.setModels(null);
    $("modelInfo").textContent = "";
    $("gesture").textContent = "";
    const id = $("model").value;
    if (!id) {
      message("modelMessage", "此记录没有可唯一关联的坐标。");
      return;
    }
    const layer = $("overlay").value;
    message("modelMessage", "正在读取坐标…");
    const geometry = (run, key) => snapshot ? snapshot.attachments[run][key].geometry :
      api("geometry/" + run + "/" + key);
    try {
      const [a, b] = await Promise.all([geometry(current.id, id), layer ? geometry(...layer.split("/")) : null]);
      if (token !== rendering) return;
      viewer.setModels(a, b);
      message("modelMessage", "");
      const info = model => model.format + " · " + model.count + " 点" +
        (model.truncated ? "（首模型 " + model.total + " 点，共 " + model.models + " 模型）" : "");
      $("modelInfo").textContent = info(a) + (b ? " + " + info(b) : "");
      $("gesture").textContent = b ? "橙色轮廓为叠加层 · 原始坐标，未对齐" :
        $("overlay").disabled ? "拖动旋转 · 选对比轨迹以叠加坐标" : "拖动旋转 · 滚轮缩放";
    } catch (error) {
      if (token === rendering) message("modelMessage", "坐标不可用：" + error.message);
    }
  }

  function facts(values) {
    const grid = node("div", null, "facts");
    for (const [label, value] of values) {
      const item = node("div", label, "fact");
      item.append(node("b", value ?? "—"));
      grid.append(item);
    }
    return grid;
  }
  function bar(label, description) {
    const row = node("div", null, "bar");
    const track = node("div");
    row.append(node("span", label), track, node("small", description));
    return row;
  }
  function session(profile, index) {
    const box = node("section", null, "panel");
    const header = node("div", null, "section-title");
    header.append(node("h2", "性能记录 " + (index + 1)), state(profile));
    box.append(header);
    const visible = [["会话用时", fmt(profile.wall_s, " s")]];
    if (profile.failures != null) visible.push(["阶段出错调用数", profile.failures]);
    if (profile.cpu_peak_mb != null) visible.push(["CPU RSS 峰值", fmt(profile.cpu_peak_mb, " MB")]);
    if (profile.queue_wait_s != null) visible.push(["排队累计", fmt(profile.queue_wait_s, " s")]);
    if (profile.backlog != null) visible.push(["积压", profile.backlog]);
    box.append(facts(visible));
    const gpu = profile.gpu_sampling;
    if (gpu?.series.length) {
      const samples = node("details");
      samples.open = reportsOnly;
      samples.append(node("summary", "GPU 设备采样 · " + gpu.series.length + " 组 · 非任务活跃率"),
        node("p", "按本报告的记录顺序编号，不是显卡编号。利用率包含其他任务，覆盖率只表示采到了多长时间。", "dim"));
      for (const device of gpu.series) {
        samples.append(facts([
          ["设备记录 " + device.position, device.sample_count + " 次采样"],
          ["时间加权利用率", fmt(device.util_pct, "%")],
          ["采样覆盖率", fmt(device.coverage_pct, "%")],
          ["采样显存峰值", fmt(device.peak_mb, " MB")],
        ]));
      }
      box.append(samples);
    } else if (gpu?.status === "unavailable") {
      box.append(node("p", "没有可用的 GPU 设备采样，无法判断利用率。", "message"));
    }
    const info = node("details");
    info.append(node("summary", "记录来源与采样说明"), node("p", profile.name, "dim"));
    if (gpu?.status === "disabled") {
      info.append(node("p", "未开启 GPU 采样。", "dim"));
      if (profile.coverage_pct != null) info.append(node("p", "CPU 采样覆盖率 " + fmt(profile.coverage_pct, "%"), "dim"));
    }
    for (const warning of profile.warnings) {
      const important = /exception|invalid|incomplete|missing|omitted|unavailable|truncat/i.test(warning);
      (important ? box : info).append(node("p", warning, important ? "message" : "dim"));
    }
    const stages = profile.stages || [];
    if (stages.length) {
      const breakdown = node("details");
      breakdown.append(node("summary", "阶段用时"), node("p", "累计时间包含重叠区间，不可相加。", "dim"));
      const max = Math.max(...stages.map(s => s.seconds)) || 1;
      for (const stage of stages) {
        const row = bar(stage.name, fmt(stage.seconds, " s") + " / " + stage.calls + " 次");
        row.lastChild.title = "累计秒数及调用次数（不是单次时长）";
        const fill = node("i");
        fill.style.width = stage.seconds / max * 100 + "%";
        row.children[1].append(fill);
        breakdown.append(row);
      }
      box.append(breakdown);
    }
    if (profile.spans?.length && profile.wall_s > 0) {
      const details = node("details");
      details.append(node("summary", "主机时间线 · 0 至 " + fmt(profile.wall_s, " s") + " · 非 GPU 活跃时间"));
      const groups = new Map();
      for (const span of profile.spans) {
        if (!groups.has(span.name)) groups.set(span.name, []);
        groups.get(span.name).push(span);
      }
      for (const [name, spans] of groups) {
        const row = bar(name, spans.length + " 次");
        const plot = svg("svg", {viewBox:"0 0 1000 12", width:"100%", height:12, preserveAspectRatio:"none"});
        const scale = 1000 / profile.wall_s;
        for (const span of spans) {
          const rect = svg("rect", {x:span.start_s * scale, y:0, width:span.duration_s * scale, height:12,
            fill:span.status === "error" ? "#ba5028" : "#217d98"});
          rect.append(svg("title", {}, name + " · " + fmt(span.start_s, " s") + " → " +
            fmt(span.start_s + span.duration_s, " s") + " · " + span.status));
          plot.append(rect);
        }
        row.children[1].append(plot);
        details.append(row);
      }
      box.append(details);
    }
    box.append(info);
    return box;
  }
  function monitor(sample) {
    const box = $("monitor");
    box.replaceChildren();
    if (!sample) {
      box.append(node("p", snapshot ? "此快照不含设备或队列采样。" :
        "未采集设备或队列状态。启动时可指定 --gpu 或 --daemon-directory DIR。", "dim"));
      return;
    }
    $("sampleTime").textContent = new Date(sample.sampled_at * 1000).toLocaleString();
    if (sample.devices.length) box.append(node("p", "整机瞬时读数，不归因于当前轨迹，也不表示 GPU 有效计算时间。", "dim"));
    for (const dev of sample.devices) {
      const gb = bytes => Number.isFinite(bytes) ? (bytes / 2 ** 30).toFixed(1) + " GiB" : "—";
      box.append(facts([["设备", "GPU " + dev.index], ["利用率", fmt(dev.utilization, "%")],
        ["空闲显存", gb(dev.free_bytes)], ["显存总量", gb(dev.total_bytes)]]));
    }
    for (const d of sample.daemons) {
      box.append(node("h3", d.name + " · " + d.state + (d.generation_verified ? "" : " · 实例未核实")));
      if (d.generation_verified) box.append(facts([["排队",d.queue_depth],["请求",d.request_count],
        ["完成",d.completed_count],["失败",d.failed_count]]));
    }
    for (const msg of sample.warnings) box.append(node("p", msg, "message"));
  }

  let lastProfiles = "", observing = false;
  async function refreshReports() {
    try {
      const profiles = snapshot ? snapshot.profiles : await api("profiles");
      const key = JSON.stringify(profiles);
      if (key !== lastProfiles) {
        $("sessions").replaceChildren(...profiles.map(session));
        if (!profiles.length) $("sessions").append(node("p", "未指定性能记录。使用 --profile SESSION 加载公开报告。", "dim"));
        lastProfiles = key;
      }
      message("reportWarning", "");
    } catch (error) {
      message("reportWarning", "性能报告刷新失败，显示内容可能已过期。请手动刷新：" + error.message);
    }
  }

  async function refreshMonitor() {
    try {
      monitor(snapshot ? snapshot.monitor : monitoring ? await api("monitor") : null);
    } catch (error) {
      $("sampleTime").textContent = "";
      $("monitor").replaceChildren(node("p", "设备与队列刷新失败：" + error.message, "message"));
    }
  }

  async function diagnostics(readReports) {
    if (observing) return;
    observing = true;
    const failures = $("failures");
    failures.replaceChildren();
    for (const r of runs.filter(r => !finished(r))) {
      const line = node("p");
      const button = node("button", title(r), "link");
      button.onclick = () => {
        $("search").value = $("status").value = "";
        tab(false);
        select(r.id);
      };
      line.append(button, "  ", state(r), "  ", r.warnings.join(" · "));
      failures.append(line);
    }
    if (!failures.childElementCount) {
      failures.append(node("p", runs.length ? "当前记录均已完成。" : "未发现运行，无法判断完成状态。", "dim"));
    }
    try {
      await Promise.all([refreshMonitor(), readReports || !lastProfiles ? refreshReports() : null]);
    } finally {
      observing = false;
      flushReload();
    }
  }

  $("dataTab").onclick = () => tab(false);
  $("perfTab").onclick = () => tab(true);
  $("search").oninput = $("status").onchange = $("order").onchange = filter;
  $("compare").onchange = () => select(selected, $("compare").value);
  $("metric").onchange = () => {
    metric = $("metric").value;
    sidebar(visibleRuns());
    table();
    curve();
  };
  $("prev").onclick = () => { page--; table(); $("tableWrap").scrollTop = 0; };
  $("next").onclick = () => { page++; table(); $("tableWrap").scrollTop = 0; };
  $("model").onchange = selectModel;
  $("overlay").onchange = showModels;
  $("reset").onclick = () => viewer.reset();
  $("reload").hidden = !!snapshot;
  $("reportHint").hidden = !!snapshot;
  $("reload").onclick = () => {
    reloadPending = true;
    flushReload();
  };
  if (!snapshot) {
    setInterval(() => { if (!document.hidden) refresh(); }, 6000);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
  }
  refresh();
})();
