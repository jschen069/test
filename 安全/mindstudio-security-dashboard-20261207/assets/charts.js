(function () {
  'use strict';

  const rootStyle = getComputedStyle(document.documentElement);
  const color = (name) => rootStyle.getPropertyValue(name).trim();
  const fontFamily = getComputedStyle(document.body).fontFamily;
  const accent = color('--accent');
  const muted = color('--muted');
  const rule = color('--rule');
  const ink = color('--ink');
  const good = color('--good');
  const warn = color('--warn');
  const bad = color('--bad');
  const surface = color('--bg2');
  const charts = [];

  function createChart(id, option) {
    const element = document.getElementById(id);
    const chart = echarts.init(element, null, { renderer: 'svg' });
    chart.setOption(Object.assign({
      animation: false,
      textStyle: { fontFamily: fontFamily, color: ink },
      tooltip: { appendToBody: true }
    }, option));
    charts.push(chart);
  }

  const metricNames = ['开源许可证', '版权合规', '分支保护', '代码评审', '二进制制品', 'Webhook安全', '令牌权限', '危险工作流', 'CI测试', '软件包发布', '安全策略', '已知漏洞'];
  createChart('chart-metrics', {
    color: [accent, muted],
    legend: { top: 8, data: ['2026-12-07', '2026-12-03'] },
    grid: { left: 20, right: 20, top: 60, bottom: 24, containLabel: true },
    tooltip: { trigger: 'axis', appendToBody: true, axisPointer: { type: 'shadow' } },
    xAxis: {
      type: 'category',
      data: metricNames,
      axisLabel: { interval: 0, rotate: 35, color: muted, fontSize: 12 },
      axisLine: { lineStyle: { color: rule } },
      axisTick: { alignWithLabel: true }
    },
    yAxis: {
      type: 'value', min: 0, max: 10,
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule } }
    },
    series: [
      { name: '2026-12-07', type: 'bar', barMaxWidth: 30, data: [10, 10, 8, 9.95, 10, 10, 10, 10, 5.35, 8.46, 10, 10] },
      { name: '2026-12-03', type: 'bar', barMaxWidth: 30, data: [8.62, 7.78, 8, 9.29, 9.56, 6.69, 4.23, 10, 4.97, 8.08, 10, 10] }
    ]
  });

  const ciData = [
    ['msot', 0], ['mscommreport', 0], ['ATK', 1], ['msit', 1], ['mstt', 1.67],
    ['msboost', 0], ['mskl', 4], ['msagent', 2.33], ['mstx', 3.67], ['msoptuner', 7.33],
    ['mskpp', 5], ['msopgen', 5.33], ['msserviceprofiler', 5], ['mspti', 6.33],
    ['msmemscope', 7], ['msopcom', 9.67], ['msopprof', 7.67], ['msprobe', 8.33],
    ['msprof', 8.33], ['mssanitizer', 8.67], ['msmonitor', 7.67], ['msmodeling', 9.33],
    ['msinsight', 9], ['msprof-analyze', 7], ['msmodelslim', 7.67], ['msdebug', 6]
  ].sort((a, b) => a[1] - b[1] || a[0].localeCompare(b[0]));

  createChart('chart-ci', {
    grid: { left: 18, right: 58, top: 22, bottom: 24, containLabel: true },
    tooltip: {
      trigger: 'axis', appendToBody: true, axisPointer: { type: 'shadow' },
      formatter: (params) => params[0].name + '<br>CI测试：<strong>' + params[0].value + ' / 10</strong>'
    },
    xAxis: {
      type: 'value', min: 0, max: 10,
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule } }
    },
    yAxis: {
      type: 'category', inverse: true,
      data: ciData.map((item) => item[0]),
      axisLabel: { color: ink, fontFamily: "'JetBrains Mono', 'Consolas', monospace", fontSize: 12 },
      axisLine: { lineStyle: { color: rule } },
      axisTick: { show: false }
    },
    series: [{
      name: 'CI测试', type: 'bar', barWidth: 16,
      data: ciData.map((item) => item[1]),
      label: { show: true, position: 'right', color: muted, formatter: '{c}' },
      itemStyle: {
        color: (params) => params.value < 4 ? bad : (params.value < 9 ? warn : good),
        borderRadius: [0, 3, 3, 0]
      },
      markLine: {
        silent: true, symbol: 'none',
        lineStyle: { color: accent, type: 'dashed' },
        label: { color: accent, formatter: '社区均值 5.35', position: 'insideEndTop' },
        data: [{ xAxis: 5.35 }]
      }
    }]
  });

  window.addEventListener('resize', () => charts.forEach((chart) => chart.resize()));
}());
