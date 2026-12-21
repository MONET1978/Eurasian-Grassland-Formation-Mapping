(function () {
  var D = window.REPORT_DATA;
  var css = getComputedStyle(document.documentElement);
  var accent = css.getPropertyValue('--accent').trim();
  var accent2 = css.getPropertyValue('--accent2').trim();
  var ink = css.getPropertyValue('--ink').trim();
  var muted = css.getPropertyValue('--muted').trim();
  var rule = css.getPropertyValue('--rule').trim();
  var bg2 = css.getPropertyValue('--bg2').trim();
  var bg = css.getPropertyValue('--bg').trim();
  var accent3 = css.getPropertyValue('--accent3').trim();
  var accent4 = css.getPropertyValue('--accent4').trim();
  var accent5 = css.getPropertyValue('--accent5').trim();

  var FONT = "'Instrument Sans', 'PingFang SC', 'Noto Sans SC', sans-serif";
  var MONO = "'JetBrains Mono', monospace";
  var PALETTE = [accent, accent2, muted, accent + '99', accent2 + '99', accent5];

  function baseGrid(extra) {
    var g = { left: 58, right: 28, top: 42, bottom: 62, containLabel: true };
    if (extra) { Object.keys(extra).forEach(function (k) { g[k] = extra[k]; }); }
    return g;
  }
  function axisCat(data, extra) {
    var a = {
      type: 'category', data: data,
      axisLine: { lineStyle: { color: rule } },
      axisTick: { show: false },
      axisLabel: { color: muted, fontFamily: FONT, fontSize: 12 },
      splitLine: { show: false }
    };
    if (extra) { Object.keys(extra).forEach(function (k) { a[k] = extra[k]; }); }
    return a;
  }
  function axisVal(extra) {
    var a = {
      type: 'value',
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: muted, fontFamily: MONO, fontSize: 11 },
      splitLine: { lineStyle: { color: rule, type: 'dashed', opacity: 0.7 } },
      nameTextStyle: { color: muted, fontFamily: FONT, fontSize: 11 }
    };
    if (extra) { Object.keys(extra).forEach(function (k) { a[k] = extra[k]; }); }
    return a;
  }
  function tooltip(extra) {
    var t = {
      appendToBody: true,
      backgroundColor: bg,
      borderColor: rule,
      borderWidth: 1,
      textStyle: { color: ink, fontFamily: FONT, fontSize: 12 },
      extraCssText: 'box-shadow: 0 6px 20px rgba(0,0,0,0.10); border-radius: 6px;'
    };
    if (extra) { Object.keys(extra).forEach(function (k) { t[k] = extra[k]; }); }
    return t;
  }
  function pct(v) { return (v * 100).toFixed(1) + '%'; }
  function init(id) {
    var el = document.getElementById(id);
    if (!el) { return null; }
    var c = echarts.init(el, null, { renderer: 'svg' });
    window.addEventListener('resize', function () { c.resize(); });
    return c;
  }
  var C = D.configs;
  var KEYS_ORDER = ['old_default', 'v01', 'v21', 'v16', 'r0_lnmlp', 'v22', 'r0_wide512', 'r0_lr5e4', 'ens3', 'tsfill'];
  function shortLabel(k) {
    var m = {
      old_default: '旧脚本默认 MLP',
      v01: 'MLP 256-128-64-32',
      v21: 'LN-MLP 256-128-64-32',
      v16: 'MLP 512-256-128-64',
      r0_lnmlp: 'LN-MLP 256×3',
      v22: 'ResMLP 256×3',
      r0_wide512: 'ResMLP 512-256-128-64',
      r0_lr5e4: 'ResMLP lr=5e-4',
      ens3: 'ResMLP + 3种子集成',
      tsfill: 'tsfill 320维集成'
    };
    return m[k] || k;
  }

  // ---------- 1. 结构消融 ----------
  (function () {
    var c = init('chart-structure-abl');
    if (!c) { return; }
    var keys = ['v01', 'v21', 'v16', 'r0_lnmlp', 'v22', 'r0_wide512'];
    var cats = keys.map(function (k) { return shortLabel(k).replace(' 256×3', '\n256×3').replace(' 256-128-64-32', '\n256-128-64-32').replace(' 512-256-128-64', '\n512-256-128-64'); });
    c.setOption({
      animation: false,
      color: [accent2, accent],
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          var i = ps[0].dataIndex; var k = keys[i];
          var r = C[k];
          return '<b>' + r.label + '</b><br>参数量/种子：' + (r.params_seed / 1e6).toFixed(2) + ' M<br>' +
            'Formation OA：' + pct(r.formation.OA) + '<br>' +
            'Alliance 软路由 OA：' + pct(r.soft.OA) + '<br>' +
            'Alliance 软路由 Macro-F1：' + pct(r.soft.MacroF1);
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 12 }, itemWidth: 14, itemHeight: 10 },
      grid: baseGrid({ bottom: 76 }),
      xAxis: axisCat(cats),
      yAxis: axisVal({ min: 0.3, max: 0.8, name: 'OA', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(1); } } }),
      series: [
        { name: 'Formation OA', type: 'bar', barGap: '8%', barWidth: '30%', data: keys.map(function (k) { return +C[k].formation.OA.toFixed(4); }), label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 10, formatter: function (p) { return p.value.toFixed(3); } } },
        { name: 'Alliance 软路由 OA', type: 'bar', barWidth: '30%', data: keys.map(function (k) { return +C[k].soft.OA.toFixed(4); }), label: { show: true, position: 'top', color: accent, fontFamily: MONO, fontSize: 10, formatter: function (p) { return p.value.toFixed(3); } } }
      ]
    });
  })();

  // ---------- 2. 架构路径瀑布 ----------
  (function () {
    var c = init('chart-decomposition');
    if (!c) { return; }
    var base = C.v01.soft.OA;
    var steps = [
      { name: 'MLP 基线\n(v01)', delta: base, total: base, type: 'base' },
      { name: '+ ResMLP 256×3', delta: C.v22.soft.OA - base, total: C.v22.soft.OA, type: 'delta' },
      { name: '+ lr 5e-4', delta: C.r0_lr5e4.soft.OA - C.v22.soft.OA, total: C.r0_lr5e4.soft.OA, type: 'delta' },
      { name: '+ 3种子集成', delta: C.ens3.soft.OA - C.r0_lr5e4.soft.OA, total: C.ens3.soft.OA, type: 'delta' },
      { name: 'best1218\n(最终)', delta: C.ens3.soft.OA, total: C.ens3.soft.OA, type: 'total' }
    ];
    var cats = steps.map(function (s) { return s.name; });
    var placeholder = [];
    var bars = [];
    steps.forEach(function (s) {
      if (s.type === 'delta') {
        placeholder.push(+(s.total - s.delta).toFixed(4));
        bars.push({ value: +s.delta.toFixed(4), label: '+' + (s.delta * 100).toFixed(1) + ' pp', itemStyle: { color: accent2 } });
      } else {
        placeholder.push(0);
        bars.push({ value: +s.total.toFixed(4), label: s.total.toFixed(3), itemStyle: { color: accent } });
      }
    });
    c.setOption({
      animation: false,
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          var i = ps[0].dataIndex; var s = steps[i];
          return '<b>' + s.name.replace('\n', ' ') + '</b><br>软路由 OA：' + pct(s.total) +
            (s.type === 'delta' ? '<br>本步增益：+' + (s.delta * 100).toFixed(2) + ' pp' : '');
        }
      }),
      grid: baseGrid({ bottom: 70 }),
      xAxis: axisCat(cats, { axisLabel: { color: muted, fontFamily: FONT, fontSize: 11, lineHeight: 15 } }),
      yAxis: axisVal({ min: 0.35, max: 0.6, name: 'Alliance 软路由 OA', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(2); } } }),
      series: [
        { name: 'placeholder', type: 'bar', stack: 'w', barWidth: '46%', itemStyle: { color: 'transparent' }, emphasis: { disabled: true }, silent: true, data: placeholder, tooltip: { show: false } },
        { name: 'OA', type: 'bar', stack: 'w', barWidth: '46%', data: bars, label: { show: true, position: 'top', color: ink, fontFamily: MONO, fontSize: 11, formatter: function (p) { var s = steps[p.dataIndex]; return s.type === 'delta' ? '+' + (s.delta * 100).toFixed(1) + ' pp' : s.total.toFixed(3); } } }
      ]
    });
  })();

  // ---------- 3. 因素贡献 ----------
  (function () {
    var c = init('chart-factors');
    if (!c) { return; }
    var fs = D.factors.slice().sort(function (a, b) { return a.effect - b.effect; });
    c.setOption({
      animation: false,
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          var i = ps[0].dataIndex; var f = fs[i];
          return '<b>' + f.name + '</b><br>软路由 OA 增益：+' + (f.effect * 100).toFixed(2) + ' pp<br><span style="color:' + muted + '">' + f.note + '</span>';
        }
      }),
      grid: baseGrid({ left: 200, right: 70, top: 20, bottom: 50 }),
      xAxis: axisVal({ name: 'OA 增益 (pp)', nameLocation: 'middle', nameGap: 28, min: 0, max: 25, axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(0); } } }),
      yAxis: axisCat(fs.map(function (f) { return f.name; }), { axisLabel: { color: ink, fontFamily: FONT, fontSize: 12 } }),
      series: [{
        type: 'bar', barWidth: '52%',
        data: fs.map(function (f) { return +(f.effect * 100).toFixed(2); }),
        itemStyle: { color: function (p) { return p.dataIndex >= 3 ? accent : accent2; } },
        label: { show: true, position: 'right', color: ink, fontFamily: MONO, fontSize: 11, formatter: function (p) { return '+' + p.value.toFixed(1) + ' pp'; } }
      }]
    });
  })();

  // ---------- 4. 四口径精度对比 ----------
  (function () {
    var c = init('chart-accuracy-4views');
    if (!c) { return; }
    var keys = ['old_default', 'v01', 'v22', 'r0_lr5e4', 'ens3'];
    var cats = keys.map(shortLabel);
    function series(name, fn, color) {
      return {
        name: name, type: 'bar', barWidth: '16%',
        itemStyle: { color: color },
        data: keys.map(function (k) { var v = fn(C[k]); return v === null ? null : +v.toFixed(4); }),
        label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 9, rotate: 90, align: 'left', verticalAlign: 'middle', distance: 4, formatter: function (p) { return p.value === null ? '' : p.value.toFixed(3); } }
      };
    }
    c.setOption({
      animation: false,
      color: [accent, accent2, accent + 'aa', muted],
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          var k = keys[ps[0].dataIndex]; var r = C[k];
          function row(n, m) { return m ? (n + '：' + pct(m.OA) + ' / Macro-F1 ' + pct(m.MacroF1) + '<br>') : ''; }
          return '<b>' + r.label + '</b><br>' + row('Formation', r.formation) + row('硬路由', r.hard) + row('软路由', r.soft) + row('Oracle', r.oracle);
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 12 }, itemWidth: 14, itemHeight: 10 },
      grid: baseGrid({ top: 64, bottom: 58 }),
      xAxis: axisCat(cats),
      yAxis: axisVal({ min: 0.15, max: 0.82, name: 'OA', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(1); } } }),
      series: [
        series('Formation OA', function (r) { return r.formation.OA; }, accent),
        series('Alliance 硬路由 OA', function (r) { return r.hard.OA; }, accent2),
        series('Alliance 软路由 OA', function (r) { return r.soft ? r.soft.OA : null; }, accent + 'aa'),
        series('Alliance Oracle OA', function (r) { return r.oracle.OA; }, muted)
      ]
    });
  })();

  // ---------- 5. 其他指标对比 ----------
  (function () {
    var c = init('chart-metrics');
    if (!c) { return; }
    var keys = ['v01', 'v22', 'r0_lr5e4', 'ens3'];
    var cats = keys.map(shortLabel);
    function s(name, metric, color) {
      return {
        name: name, type: 'bar', barWidth: '15%', itemStyle: { color: color },
        data: keys.map(function (k) { return +C[k].soft[metric].toFixed(4); }),
        label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 9, rotate: 90, align: 'left', verticalAlign: 'middle', distance: 4, formatter: function (p) { return p.value.toFixed(3); } }
      };
    }
    c.setOption({
      animation: false,
      color: [accent, accent2, accent + 'aa', muted],
      tooltip: tooltip({ trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: function (v) { return pct(v); } }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 12 }, itemWidth: 14, itemHeight: 10 },
      grid: baseGrid({ top: 64, bottom: 50 }),
      xAxis: axisCat(cats),
      yAxis: axisVal({ min: 0.2, max: 0.62, name: '指标值', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(2); } } }),
      series: [
        s('Macro-F1', 'MacroF1', accent),
        s('Weighted-F1', 'WeightedF1', accent2),
        s('Balanced Accuracy', 'BalancedAcc', accent + 'aa'),
        s('Kappa', 'Kappa', muted)
      ]
    });
  })();

  // ---------- 6. 父模型学习曲线 ----------
  (function () {
    var c = init('chart-learning-curve');
    if (!c) { return; }
    var keys = ['old_default', 'v01', 'v21', 'v22', 'r0_lr5e4'];
    var colors = [muted, accent2, accent4, accent, accent3];
    c.setOption({
      animation: false,
      color: colors,
      tooltip: tooltip({
        trigger: 'axis',
        formatter: function (ps) {
          var s = '<b>epoch ' + ps[0].axisValue + '</b><br>';
          ps.forEach(function (p) { s += p.marker + p.seriesName + '：' + pct(p.value) + '<br>'; });
          return s;
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 11 }, itemWidth: 16, itemHeight: 8 },
      grid: baseGrid({ top: 58, bottom: 50, left: 52 }),
      xAxis: axisVal({ name: 'epoch', min: 1, max: 265, axisLabel: { color: muted, fontFamily: MONO, fontSize: 11 } }),
      yAxis: axisVal({ name: '验证集 OA（7 epoch 滑动平均）', min: 0.45, max: 0.78, axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(2); } } }),
      series: keys.map(function (k) {
        var cu = D.curves[k];
        var offset = 7; // smooth window: align to original epoch index
        var data = cu.val_acc.map(function (v, i) { return [i + offset, +v.toFixed(4)]; });
        return { name: shortLabel(k), type: 'line', showSymbol: false, smooth: true, lineStyle: { width: 2 }, data: data };
      })
    });
  })();

  // ---------- 7. 类别预测完整性 ----------
  (function () {
    var c = init('chart-completeness');
    if (!c) { return; }
    var keys = ['old_default', 'v01', 'v21', 'v16', 'r0_lnmlp', 'v22', 'r0_wide512', 'r0_lr5e4', 'ens3'];
    var cats = keys.map(function (k) { return shortLabel(k).replace('ResMLP lr=5e-4', 'ResMLP lr5e-4').replace('ResMLP + 3种子集成', 'ResMLP+集成'); });
    c.setOption({
      animation: false,
      color: [accent2, muted, accent],
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          var k = keys[ps[0].dataIndex]; var r = C[k]; var comp = r.completeness;
          return '<b>' + r.label + '</b><br>' +
            'F1=0 的 Alliance：' + comp.n_zero + ' / 275<br>' +
            'F1<0.2 的 Alliance：' + comp.n_lt02 + ' / 275<br>' +
            'F1<0.5 的 Alliance：' + comp.n_lt05 + ' / 275<br>' +
            '实际预测到的 Alliance：' + comp.n_pred_classes + ' / 275<br>' +
            '口径：' + (r.main_routing === 'soft' ? '软路由' : '硬路由（该次未计算软路由）');
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 11 }, itemWidth: 14, itemHeight: 10 },
      grid: baseGrid({ top: 56, bottom: 84 }),
      xAxis: axisCat(cats, { axisLabel: { color: muted, fontFamily: FONT, fontSize: 11, rotate: 22 } }),
      yAxis: [
        axisVal({ name: 'Alliance 类数', min: 0, max: 140, axisLabel: { color: muted, fontFamily: MONO, fontSize: 11 } }),
        axisVal({ name: '预测到的类数', min: 0, max: 275, splitLine: { show: false }, axisLabel: { color: accent, fontFamily: MONO, fontSize: 11 } })
      ],
      series: [
        { name: 'F1 = 0 的类数', type: 'bar', barWidth: '26%', data: keys.map(function (k) { return C[k].completeness.n_zero; }), label: { show: true, position: 'top', color: accent2, fontFamily: MONO, fontSize: 10 } },
        { name: 'F1 < 0.2 的类数', type: 'bar', barWidth: '26%', data: keys.map(function (k) { return C[k].completeness.n_lt02; }), label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 10 } },
        { name: '实际预测到的类数（右轴）', type: 'line', yAxisIndex: 1, smooth: true, symbol: 'circle', symbolSize: 6, lineStyle: { width: 2 }, data: keys.map(function (k) { return C[k].completeness.n_pred_classes; }) }
      ]
    });
  })();

  // ---------- 8. 支持度分箱覆盖 ----------
  (function () {
    var c = init('chart-support-bins');
    if (!c) { return; }
    var keys = ['v01', 'v22', 'ens3'];
    var bins = ['2-4', '5-9', '10-19', '≥20'];
    c.setOption({
      animation: false,
      color: [accent2, accent, accent3],
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          var s = '<b>测试集样本数 ' + ps[0].axisValue + '</b><br>';
          ps.forEach(function (p) {
            var k = keys[p.seriesIndex];
            var b = C[k].support_bins.filter(function (x) { return x.bin === ps[0].axisValue; })[0];
            s += p.marker + C[k].label + '：F1>0 占 ' + (b.frac_f1_pos * 100).toFixed(1) + '%，平均 F1 ' + b.mean_f1.toFixed(3) + '（' + b.n_class + ' 类）<br>';
          });
          return s;
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 12 }, itemWidth: 14, itemHeight: 10 },
      grid: baseGrid({ top: 56, bottom: 50 }),
      xAxis: axisCat(bins, { name: '测试集每类样本数', nameLocation: 'middle', nameGap: 30, nameTextStyle: { color: muted, fontFamily: FONT, fontSize: 11 } }),
      yAxis: axisVal({ min: 0, max: 1.08, name: 'F1>0 的类别比例', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return (v * 100).toFixed(0) + '%'; } } }),
      series: keys.map(function (k) {
        return {
          name: shortLabel(k), type: 'bar', barWidth: '20%',
          data: bins.map(function (b) {
            var row = C[k].support_bins.filter(function (x) { return x.bin === b; })[0];
            return row && row.frac_f1_pos !== null ? +row.frac_f1_pos.toFixed(4) : null;
          }),
          label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 10, formatter: function (p) { return p.value === null ? '' : (p.value * 100).toFixed(0) + '%'; } }
        };
      })
    });
  })();

  // ---------- 9. 逐 Formation 类别 F1 ----------
  (function () {
    var c = init('chart-formation-f1');
    if (!c) { return; }
    var keys = ['v01', 'v22', 'ens3'];
    var fnames = C.v22.formation_class.map(function (r) { return r.name; });
    c.setOption({
      animation: false,
      color: [accent2, accent, accent3],
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          var i = ps[0].dataIndex;
          var s = '<b>' + fnames[i] + '</b><br>';
          ps.forEach(function (p) {
            var k = keys[p.seriesIndex];
            var row = C[k].formation_class[i];
            s += p.marker + C[k].label + '：类均 F1 ' + row.mean_f1.toFixed(3) + '，F1=0 类数 ' + row.n_zero + '/' + row.n_classes + '<br>';
          });
          return s;
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 12 }, itemWidth: 14, itemHeight: 10 },
      grid: baseGrid({ top: 56, bottom: 76 }),
      xAxis: axisCat(fnames, { axisLabel: { color: muted, fontFamily: FONT, fontSize: 11, interval: 0, width: 76, overflow: 'break', lineHeight: 14 } }),
      yAxis: axisVal({ min: 0, max: 0.62, name: '组内 Alliance 平均 F1', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(1); } } }),
      series: keys.map(function (k) {
        return {
          name: shortLabel(k), type: 'bar', barWidth: '20%',
          data: C[k].formation_class.map(function (r) { return +r.mean_f1.toFixed(4); }),
          label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 9, formatter: function (p) { return p.value.toFixed(2); } }
        };
      })
    });
  })();

  // ---------- 10. 校准曲线 ----------
  (function () {
    var c = init('chart-calibration');
    if (!c) { return; }
    var keys = ['v01', 'v22', 'r0_lr5e4', 'ens3'];
    var colors = [accent2, accent, accent3, muted];
    var series = keys.map(function (k, idx) {
      var curve = C[k].reliability.calibration.filter(function (b) { return b.n >= 15; });
      return {
        name: shortLabel(k), type: 'line', smooth: true, symbol: 'circle', symbolSize: 6,
        lineStyle: { width: 2, color: colors[idx] }, itemStyle: { color: colors[idx] },
        data: curve.map(function (b) { return [+b.mid.toFixed(3), +b.acc.toFixed(3)]; })
      };
    });
    series.push({
      name: '理想校准线', type: 'line', showSymbol: false, silent: true,
      lineStyle: { width: 1.5, type: 'dashed', color: rule }, itemStyle: { color: rule },
      data: [[0, 0], [1, 1]], tooltip: { show: false }
    });
    c.setOption({
      animation: false,
      tooltip: tooltip({
        trigger: 'item',
        formatter: function (p) {
          if (!p.value || p.seriesName === '理想校准线') { return ''; }
          return p.marker + p.seriesName + '<br>平均置信度：' + pct(p.value[0]) + '<br>实际正确率：' + pct(p.value[1]);
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 11 }, itemWidth: 14, itemHeight: 8 },
      grid: baseGrid({ top: 56, bottom: 58 }),
      xAxis: axisVal({ min: 0, max: 1, name: '平均置信度', nameLocation: 'middle', nameGap: 30, axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(1); } } }),
      yAxis: axisVal({ min: 0, max: 1, name: '实际正确率', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(1); } } }),
      series: series
    });
  })();

  // ---------- 11. 风险-覆盖曲线 ----------
  (function () {
    var c = init('chart-risk-coverage');
    if (!c) { return; }
    var keys = ['v01', 'v22', 'r0_lr5e4', 'ens3'];
    var colors = [accent2, accent, accent3, muted];
    c.setOption({
      animation: false,
      tooltip: tooltip({
        trigger: 'item',
        formatter: function (p) {
          if (!p.value) { return ''; }
          return p.marker + p.seriesName + '<br>保留覆盖率：' + pct(p.value[0]) + '<br>保留样本准确率：' + pct(p.value[1]);
        }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 11 }, itemWidth: 14, itemHeight: 8 },
      grid: baseGrid({ top: 56, bottom: 60 }),
      xAxis: axisVal({ min: 0, max: 1, name: '保留覆盖率（置信度阈值以上样本占比）', nameLocation: 'middle', nameGap: 32, axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(1); } } }),
      yAxis: axisVal({ min: 0.4, max: 1.02, name: '保留样本准确率', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(1); } } }),
      series: keys.map(function (k, idx) {
        var rc = C[k].reliability.risk_coverage.filter(function (r) { return r.acc !== null; });
        var pts = rc.map(function (r) { return [+r.coverage.toFixed(4), +r.acc.toFixed(4)]; }).sort(function (a, b) { return a[0] - b[0]; });
        return { name: shortLabel(k), type: 'line', smooth: true, symbol: 'circle', symbolSize: 6, lineStyle: { width: 2, color: colors[idx] }, itemStyle: { color: colors[idx] }, data: pts };
      })
    });
  })();

  // ---------- 12. 成本-精度散点 ----------
  (function () {
    var c = init('chart-cost');
    if (!c) { return; }
    var keys = ['v01', 'r0_lnmlp', 'v16', 'v22', 'r0_lr5e4', 'r0_wide512', 'ens3'];
    var pts = keys.map(function (k) {
      var r = C[k];
      var paramsM = k === 'ens3' ? r.params_seed * 3 / 1e6 : r.params_seed / 1e6;
      return { key: k, value: [+paramsM.toFixed(2), +r.soft.OA.toFixed(4)], label: shortLabel(k) };
    });
    c.setOption({
      animation: false,
      tooltip: tooltip({
        trigger: 'item',
        formatter: function (p) {
          var r = C[p.data.key];
          var paramsM = p.data.key === 'ens3' ? r.params_seed * 3 / 1e6 : r.params_seed / 1e6;
          return '<b>' + r.label + '</b><br>参数量（层次模型）：' + paramsM.toFixed(2) + ' M<br>Alliance 软路由 OA：' + pct(r.soft.OA) + '<br>Macro-F1：' + pct(r.soft.MacroF1);
        }
      }),
      grid: baseGrid({ left: 60, right: 60, top: 30, bottom: 62 }),
      xAxis: axisVal({ type: 'log', min: 0.8, max: 30, name: '参数量 (M，对数轴)', nameLocation: 'middle', nameGap: 32, axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v + 'M'; } } }),
      yAxis: axisVal({ min: 0.42, max: 0.6, name: 'Alliance 软路由 OA', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(2); } } }),
      series: [{
        type: 'scatter', symbolSize: 13,
        itemStyle: { color: accent, borderColor: bg, borderWidth: 2 },
        data: pts,
        label: {
          show: true, position: 'top', color: ink, fontFamily: FONT, fontSize: 11,
          formatter: function (p) { return p.data.label; }
        },
        labelLayout: { moveOverlap: 'shiftY' }
      }]
    });
  })();

  // ---------- 13. tsfill 稳健性 ----------
  (function () {
    var c = init('chart-tsfill');
    if (!c) { return; }
    var a = C.ens3, b = C.tsfill;
    c.setOption({
      animation: false,
      color: [accent, accent2],
      tooltip: tooltip({
        trigger: 'axis', axisPointer: { type: 'shadow' },
        valueFormatter: function (v) { return pct(v); }
      }),
      legend: { top: 4, textStyle: { color: ink, fontFamily: FONT, fontSize: 12 }, itemWidth: 14, itemHeight: 10 },
      grid: baseGrid({ top: 56, bottom: 46 }),
      xAxis: axisCat(['Formation OA', '硬路由 OA', '软路由 OA', 'Oracle OA']),
      yAxis: axisVal({ min: 0.5, max: 0.78, name: 'OA', axisLabel: { color: muted, fontFamily: MONO, fontSize: 11, formatter: function (v) { return v.toFixed(2); } } }),
      series: [
        { name: 'deleted1217（315 维）', type: 'bar', barWidth: '24%', data: [a.formation.OA, a.hard.OA, a.soft.OA, a.oracle.OA].map(function (v) { return +v.toFixed(4); }), label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 10, formatter: function (p) { return p.value.toFixed(3); } } },
        { name: 'tsfill（320 维）', type: 'bar', barWidth: '24%', data: [b.formation.OA, b.hard.OA, b.soft.OA, b.oracle.OA].map(function (v) { return +v.toFixed(4); }), label: { show: true, position: 'top', color: muted, fontFamily: MONO, fontSize: 10, formatter: function (p) { return p.value.toFixed(3); } } }
      ]
    });
  })();

  // ---------- Mermaid ----------
  if (window.mermaid) {
    window.mermaid.initialize({ startOnLoad: true, theme: 'neutral', securityLevel: 'loose' });
  }
})();
