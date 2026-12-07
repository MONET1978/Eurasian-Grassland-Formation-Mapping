// =====================================================================
// EA_QTP_315Features.js
// 欧亚草地群系特征提取 —— 双轨输出
//
//   轨道 A（基座 315 维）：严格对齐 traindata/XJtraindata20250626_2.csv
//                          的列名与列序（已逐列核对：14 aet + 3 地形 +
//                          23 EVI + 23 FPAR + 23 LAI + 28 LST + 23 NDVI +
//                          28 PR + 14 SOIL + 23 GPP + 113 SR = 315），
//                          可直接复用于已训练模型推理。
//   轨道 B（增强 ~37 维）：物候指标 / 光谱指数 / 地形修正 / 气候派生，
//                          用于重训与对比实验。
//
// 坐标系 EPSG:4326，分辨率 250 m。
//
// 样点表（2026-12-03 版 Samples/EA_sampledata_1203.csv）：
//   43,170 行 × 14 列；6 个地区：青藏高原 17,487、中亚 8,410、内蒙 7,315、
//   黑吉辽甘肃宁夏 6,698、新疆 3,223、蒙古 37。
//   487 个 num、486 个 Alliance（1 个 Alliance 对应 2 个 num）、8 个 Formation；
//   植被型组仅 C 草本植被（草地）37,977 与 D 荒漠 5,193，已无 A/B/E/F/G。
//   数据条数 1–5,570（中位 317），作为 NRows 属性导出，便于后续按记录数加权。
//
//   上传 GEE 用 Samples/upload/EA_sampledata_gee1203.csv（ASCII 列名，43,168 行）：
//     Index, Region, X, Y, Alliance, Formation, Group, SubFormation, num, NRows
//   映射：Formation ← 2020植被型，Group ← 2020植被型组，
//         SubFormation ← 2020亚型，Region ← 地区/国家，NRows ← 数据条数。
//   该 CSV 仅剔除 2 行投影坐标（X≈1.17e8 / 8.75e7，无法构成经纬度点位），
//   其余样本全部保留。
//
// 样点表已知缺陷（脚本只做过滤与提示，不在特征阶段修数据）：
//   1) 105 行位于旧 AOI 北界 60°N 以北：104 行中亚（Y 60.09–67.42，含哈萨克斯坦
//      北部与西西伯利亚南缘草甸）与 1 行新疆 Y=86.49 误点。AOI 北界已放宽到
//      68°N 以纳入全部有效样点，Y=86.49 的误点仍会被 AOI 排除。
//   2) 6,375 行落在重复坐标上（36,795 个唯一像元），原样导出，交由下游
//      在特征落地后按像元去重、剔除标签冲突。
//   3) 1 个 Alliance 对应 2 个 num，建标签映射时需按 num 为准核对。
//
// 说明：
//   1) 基座沿用原表的"原始 DN 值"口径（EVI/NDVI/LAI/FPAR/GPP/SR/LST 均为
//      GEE 原始整型，未乘比例因子），以保证与已有点表数值域一致。
//   2) 基座的时间范围与岩性完全照搬原表：AET/SOIL 2020-2021、EVI/NDVI/
//      LAI/FPAR/LST 2022、GPP/SR 2023、PR 2001-2012+2018-2021。原表的
//      时相错配属于"继承缺陷"，增强轨道才做了单一年份统一。
//   3) 本脚本只做样点采样：输出 CSV = 原始样点坐标 + 标签 + 影像特征，
//      一行一样点，不做整幅栅格导出（354 波段整幅体积 500+ GB，配额无法承受）。
//   4) 训练对齐口径：INCLUDE_ENHANCED = false 时输出 315 列特征，列名与列序
//      同 traindata/XJtraindata20250626_2.csv，可直接喂已训练模型。
//   5) 43,167 个 AOI 内样点按 BATCH_SIZE=4000 拆成 11 个导出任务，文件名沿用
//      历史的 QTP315_samples_b00..b10 前缀。
// =====================================================================

// ---------- 0. 顶层规则与配置 ----------
// 分类层级 <-> 字段/模型层级的对应关系（全脚本与下游统一口径）：
//   群系   -> 'alliance'，即样点表 Alliance 字段，num 为群系编码
//   植被型 -> 'formation'，即样点表 Formation 字段（源表列名 2020植被型）
// 层级关系为 植被型 ⊃ 群系：一个植被型下含多个群系，禁止把群系当植被型使用
var RULES = {
  '群系': 'alliance',
  '植被型': 'formation'
};

// 北界由 60°N 放宽到 68°N：1203 表有 104 个中亚样点位于 60.09–67.42°N
// （哈萨克斯坦北部、西西伯利亚南缘草甸），旧界线会把它们整体排除；
// Y=86.49 的误点仍被排除
var AOI = ee.Geometry.Rectangle([16.15973, 25.98996, 135.08739, 68.0], null, false);
var SCALE = 250;               // 采样分辨率，与训练表 250 m 一致
var INCLUDE_ENHANCED = false;  // false = 仅 315 维基座，与已训练模型对齐

var POINTS_ASSET = '';         // 上传 Samples/upload/EA_sampledata_gee1203.csv 后得到的 table 资产 ID
var BATCH_SIZE = 4000;         // 每个导出任务的样点数；上传 43,168 点，AOI 内 43,167 -> 11 个任务
var DRIVE_FOLDER = 'QTP_features_315';  // 历史命名，保持下游目录约定

// 样点表列名契约（ASCII）：GEE 会改写中文/含斜杠的列名，故上传前统一改名
// 其中 Alliance=群系、Formation=植被型，与顶层 RULES 对应
// 注：采样已改用 reduceRegions，输入要素的全部属性会自动带入输出，此清单仅作列名核对
var SAMPLE_PROPS = ['Index', 'Region', 'X', 'Y', 'Alliance', 'Formation',
                    'Group', 'SubFormation', 'num', 'NRows'];

// 采样前过滤：只筛点，不改样点表本身，所有环节可打印核对
var GROUP_PREFIXES = ['C', 'D'];  // 1203 表只有 C 草地与 D 荒漠；只做草地改 ['C']

// ---------- 1. 工具函数 ----------
/**
 * 数字补零到两位，用于拼装 01..12 的月份编号。
 * @param {number} n 0-99 的整数
 * @return {string} 两位字符串，如 3 -> '03'
 */
function pad2(n) { return n < 10 ? '0' + n : '' + n; }

/**
 * 把 ISO 日期串压成原表使用的 6 位年份标签。
 * 原表列名规则为 YYMMDD（如 NDVI220101），故需去掉世纪位与连字符。
 * @param {string} ds ISO 日期串，如 '2022-01-01'
 * @return {string} 6 位标签，如 '220101'
 */
function tagOf(ds) { return ds.slice(2).replace(/-/g, ''); }

var MM_DD = ['01-01', '01-17', '02-02', '02-18', '03-06', '03-22', '04-07', '04-23',
             '05-09', '05-25', '06-10', '06-26', '07-12', '07-28', '08-13', '08-29',
             '09-14', '09-30', '10-16', '11-01', '11-17', '12-03', '12-19'];

/**
 * 生成某年的 23 个 16 天合成起始日期（MM_DD 已按 16 天步长硬编码）。
 * 原表的 EVI/NDVI/LST/GPP 均按此 16 天网格取样，故此处保持一致。
 * @param {number} year 年份，如 2022
 * @return {Array<string>} 23 个 ISO 日期串
 */
function datesOf(year) {
  return MM_DD.map(function (md) { return year + '-' + md; });
}

// FPAR / LAI 在原表中的后 5 期使用 8 日相位的另一套日期
var MM_DD_B = MM_DD.slice(0, 18).concat(['10-24', '11-09', '11-25', '12-11', '12-27']);
/**
 * 生成 FPAR / LAI 专用的 23 个日期。
 * MOD15A2H 为 8 天产品，原表前 18 期落在 16 天网格上，末 5 期（10-24 起）
 * 因 8 天相位偏移而重新对齐，必须与主网格分开，否则列名无法对齐。
 * @param {number} year 年份，如 2022
 * @return {Array<string>} 23 个 ISO 日期串
 */
function datesOfB(year) {
  return MM_DD_B.map(function (md) { return year + '-' + md; });
}

var DOY16 = [];
for (var i = 0; i < 23; i++) { DOY16.push(1 + i * 16); }

// ---------- 2. 基座轨道 A（315 维） ----------

// 2.1 TerraClimate —— aet / pr / soil（4 km、月值，比例因子 0.1）
//     注意：降水波段在 GEE 资产中的 ID 是 'pr'（源产品文档写作 ppt），不能写 'ppt'
var TC = 'IDAHO_EPSCOR/TERRACLIMATE';

/**
 * TerraClimate 年累积量（用于 aet、pr 这类"月值可加"的变量）。
 * TerraClimate 月值单位为 mm/月、DN 比例因子 0.1，故先求和再 ×0.1 还原 mm/年。
 * @param {string} band TerraClimate 波段名，如 'aet' / 'pr' / 'pet'
 * @param {number} y 目标年份
 * @return {ee.Image} 单波段年累积量影像（mm/年）
 */
function tcAnnSum(band, y) {
  return ee.ImageCollection(TC)
    .filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1))
    .select([band]).sum().multiply(0.1);
}

/**
 * TerraClimate 年均值（用于 soil、vpd 这类"瞬时状态"变量，不能相加）。
 * @param {string} band TerraClimate 波段名，如 'soil' / 'vpd'
 * @param {number} y 目标年份
 * @return {ee.Image} 单波段年均值影像
 */
function tcAnnMean(band, y) {
  return ee.ImageCollection(TC)
    .filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1))
    .select([band]).mean().multiply(0.1);
}

/**
 * 取 TerraClimate 指定年月的单景月值。
 * 该集合每月仅一景，用 first() 取该月影像，再 ×0.1 还原物理量。
 * @param {string} band TerraClimate 波段名
 * @param {number} y 年份
 * @param {number} m 月份（1-12）
 * @return {ee.Image} 单波段月值影像
 */
function tcMonth(band, y, m) {
  var s = ee.Date.fromYMD(y, m, 1);
  return ee.ImageCollection(TC)
    .filterDate(s, s.advance(1, 'month'))
    .select([band]).first().multiply(0.1);
}

// aet：2020-2021 年值 + 2021 月值
var aetImgs = [
  tcAnnSum('aet', 2020).rename('aet2020'),
  tcAnnSum('aet', 2021).rename('aet2021')
];
for (var m = 1; m <= 12; m++) {
  aetImgs.push(tcMonth('aet', 2021, m).rename('aet21' + pad2(m)));
}

// soil：2020-2021 年值 + 2021 月值
var soilImgs = [
  tcAnnMean('soil', 2020).rename('SOIL2020'),
  tcAnnMean('soil', 2021).rename('SOIL2021')
];
for (var m2 = 1; m2 <= 12; m2++) {
  soilImgs.push(tcMonth('soil', 2021, m2).rename('SOIL21' + pad2(m2)));
}

// pr：2001-2012 与 2018-2021 年值（按原表 /12 折算为月均）+ 2021 月值
var prImgs = [];
[2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008,
 2009, 2010, 2011, 2012, 2018, 2019, 2020, 2021].forEach(function (y) {
  prImgs.push(tcAnnSum('pr', y).divide(12).rename('PR' + y));
});
for (var m3 = 1; m3 <= 12; m3++) {
  prImgs.push(tcMonth('pr', 2021, m3).rename('PR21' + pad2(m3)));
}

// 2.2 MODIS 合成为 16 天段
/**
 * 把一个 16 天窗口内的 MODIS 影像合成为单期。
 * 不同产品原生合成周期不同（MOD13Q1 为 16 天、MOD11A2/15A2H/17A2H 为 8 天），
 * 因此通过 mode 统一到 16 天尺度，保证所有时序特征在时间上可对齐。
 * @param {string} colId 影像集合 ID
 * @param {string} band 需保留的波段名
 * @param {string} ds 窗口起始日期（ISO 串）
 * @param {string} mode 'first' 取首景（16 天产品）、'sum' 累加（GPP）、'mean' 平均（8 天产品）
 * @return {ee.Image} 单波段合成影像（未施加比例因子，保持原始 DN）
 */
function comp16(colId, band, ds, mode) {
  var s = ee.Date(ds);
  var col = ee.ImageCollection(colId)
    .filterDate(s, s.advance(16, 'day'))
    .select([band]);
  if (mode === 'first') { return col.first(); }
  if (mode === 'sum') { return col.sum(); }
  return col.mean();
}

// EVI / NDVI（MOD13Q1，250 m，16 天）
var eviImgs = datesOf(2022).map(function (d) {
  return comp16('MODIS/061/MOD13Q1', 'EVI', d, 'first').rename('EVI' + tagOf(d));
});
var ndviImgs = datesOf(2022).map(function (d) {
  return comp16('MODIS/061/MOD13Q1', 'NDVI', d, 'first').rename('NDVI' + tagOf(d));
});

// LAI / FPAR（MOD15A2H，500 m，8 天 -> 16 天均值）
var laiImgs = datesOfB(2022).map(function (d) {
  return comp16('MODIS/061/MOD15A2H', 'Lai_500m', d, 'mean').rename('LAI' + tagOf(d));
});
var fparImgs = datesOfB(2022).map(function (d) {
  return comp16('MODIS/061/MOD15A2H', 'Fpar_500m', d, 'mean').rename('FPAR' + tagOf(d));
});

// GPP（MOD17A2H，500 m，8 天 -> 16 天求和）
var gppImgs = datesOf(2023).map(function (d) {
  return comp16('MODIS/061/MOD17A2H', 'Gpp', d, 'sum').rename('GPP' + tagOf(d));
});

// LST（MOD11A2，1 km，8 天 -> 16 天均值）
var lstImgs = [2018, 2019, 2020, 2021, 2022].map(function (y) {
  var s = ee.Date.fromYMD(y, 1, 1);
  return ee.ImageCollection('MODIS/061/MOD11A2')
    .filterDate(s, s.advance(1, 'year'))
    .select(['LST_Day_1km']).mean().rename('LST' + y);
});
datesOf(2022).forEach(function (d) {
  lstImgs.push(comp16('MODIS/061/MOD11A2', 'LST_Day_1km', d, 'mean')
    .rename('LST' + tagOf(d)));
});

// 2.3 地表反射率 SR（2023，按原表 113 列的日期/波段组合还原）
var SR_FULL_A = ['2023-01-01', '2023-01-09', '2023-01-17', '2023-01-25',
                 '2023-02-02', '2023-02-10', '2023-02-18', '2023-02-26'];
var SR_B01_ONLY = ['2023-03-06', '2023-03-14', '2023-03-22', '2023-03-30',
                   '2023-04-07', '2023-04-15', '2023-04-23'];
var SR_B07_ONLY = ['2023-07-04'];
var SR_FULL_B = ['2023-07-12', '2023-07-20', '2023-07-28', '2023-08-05',
                 '2023-08-13', '2023-08-21', '2023-08-29'];

var SRCOL = ee.ImageCollection('MODIS/061/MOD09A1')
  .filterDate('2023-01-01', '2024-01-01');

/**
 * 取 MOD09A1 中距离目标日期最近的一景，并抽取指定波段。
 * 原表 SR 列并非每期都含 7 个波段（部分日期仅 b01 或仅 b07），
 * 故用 bandIdx 精确控制当期输出哪些波段，保证 113 列与训练表逐一对应。
 * @param {string} ds 目标日期（ISO 串）
 * @param {Array<number>} bandIdx 波段序号数组，如 [1,2,3,4,5,6,7] 或 [1]
 * @return {ee.Image} 多波段影像，波段名形如 SR230101b01
 */
function srAt(ds, bandIdx) {
  var t = ee.Date(ds).millis();
  // 给集合内每景写入与目标时间的绝对差，排序后取最近一景，避免云/缺期导致空集
  var img = SRCOL.map(function (x) {
    return x.set('dt', ee.Number(x.get('system:time_start')).subtract(t).abs());
  }).sort('dt').first();
  var src = bandIdx.map(function (b) { return 'sur_refl_b0' + b; });
  var out = bandIdx.map(function (b) { return 'SR' + tagOf(ds) + 'b0' + b; });
  return img.select(src, out);
}

var srImgs = [];
SR_FULL_A.forEach(function (d) { srImgs.push(srAt(d, [1, 2, 3, 4, 5, 6, 7])); });
SR_B01_ONLY.forEach(function (d) { srImgs.push(srAt(d, [1])); });
SR_B07_ONLY.forEach(function (d) { srImgs.push(srAt(d, [7])); });
SR_FULL_B.forEach(function (d) { srImgs.push(srAt(d, [1, 2, 3, 4, 5, 6, 7])); });

// 2.4 地形静态量（SRTM 30 m）
var dem = ee.Image('USGS/SRTMGL1_003');
var ter = ee.Terrain.products(dem);
var terrainBase = [
  ter.select('aspect').rename('Aspect'),
  dem.rename('DSM'),
  ter.select('slope').rename('Slope')
];

// 2.5 按 F01..F13 顺序拼接基座
var baseImgs = []
  .concat(aetImgs)
  .concat(terrainBase)
  .concat(eviImgs)
  .concat(fparImgs)
  .concat(laiImgs)
  .concat(lstImgs)
  .concat(ndviImgs)
  .concat(prImgs)
  .concat(soilImgs)
  .concat(gppImgs)
  .concat(srImgs);

var stackBase = ee.Image.cat(baseImgs);

// ---------- 3. 增强轨道 B（~37 维） ----------

// 3.1 物候指标：由 23 期 16 天序列派生
/**
 * 把某年的 23 期合成结果拼成一条多波段时序影像，供物候指标计算。
 * 与基座不同，此处统一使用 2023 年，使增强轨道的物候与 GPP/SR 同相。
 * @param {string} colId 影像集合 ID
 * @param {string} band 波段名，如 'NDVI'
 * @param {number} year 年份
 * @return {ee.Image} 23 波段的 float 时序影像
 */
function seq16(colId, band, year) {
  return ee.Image.cat(datesOf(year).map(function (d) {
    return comp16(colId, band, d, 'first');
  })).float();
}

/**
 * 由 23 期时序派生 7 个物候指标：最大值、最小值、振幅、积分、
 * 变异系数、生长季始（SOS）、生长季末（EOS）。
 * SOS/EOS 采用动态阈值法：阈值 = 最小值 + 20% 振幅，取首次/末次越阈的日期序号。
 * @param {ee.Image} seq 多波段时序影像（每波段为一期）
 * @param {string} prefix 输出波段名前缀，如 'ph_ndvi'
 * @return {ee.Image} 7 波段物候特征影像
 */
function pheno(seq, prefix) {
  // 跨波段（即跨时间）统计：Image.reduce 会把同一像元的所有波段归约成单值
  var mx = seq.reduce(ee.Reducer.max()).rename(prefix + '_max');
  var mn = seq.reduce(ee.Reducer.min()).rename(prefix + '_min');
  var mean = seq.reduce(ee.Reducer.mean()).rename(prefix + '_mean');
  var sd = seq.reduce(ee.Reducer.stdDev()).rename(prefix + '_sd');
  var integ = seq.reduce(ee.Reducer.sum()).rename(prefix + '_int');
  var amp = mx.subtract(mn).rename(prefix + '_amp');
  var cv = sd.divide(mean).rename(prefix + '_cv');

  // 阈值 = 最小值 + 20% 振幅；green 为布尔时序，标记每期是否已返青
  var thr = mn.add(amp.multiply(0.2));
  var green = seq.gt(thr);
  // 把每期替换为其 DOY 常量，仅在"已返青"像元保留，再取最小/最大值即得始末日期
  var doyImgs = DOY16.map(function (d, k) {
    return ee.Image.constant(d).updateMask(green.select([k])).rename(prefix + '_d' + k);
  });
  var sos = ee.ImageCollection(doyImgs).min().rename(prefix + '_sos');
  var eos = ee.ImageCollection(doyImgs).max().rename(prefix + '_eos');

  return ee.Image.cat([mx, mn, amp, integ, cv, sos, eos]);
}

var ndviSeq23 = seq16('MODIS/061/MOD13Q1', 'NDVI', 2023);
var eviSeq23 = seq16('MODIS/061/MOD13Q1', 'EVI', 2023);
var phenoImgs = [].concat(pheno(ndviSeq23, 'ph_ndvi'), pheno(eviSeq23, 'ph_evi'));

// 3.2 光谱指数：2023 生长季中值（反射率 0-1）
var srGS = ee.ImageCollection('MODIS/061/MOD09A1')
  .filterDate('2023-06-01', '2023-09-01')
  .select(['sur_refl_b01', 'sur_refl_b02', 'sur_refl_b03', 'sur_refl_b04',
           'sur_refl_b05', 'sur_refl_b06', 'sur_refl_b07'])
  .median().multiply(0.0001);

var b1 = srGS.select('sur_refl_b01');
var b2 = srGS.select('sur_refl_b02');
var b3 = srGS.select('sur_refl_b03');
var b4 = srGS.select('sur_refl_b04');
var b5 = srGS.select('sur_refl_b05');
var b6 = srGS.select('sur_refl_b06');
var b7 = srGS.select('sur_refl_b07');

var ndviPk = b2.subtract(b1).divide(b2.add(b1)).rename('ndvi_pk');
var eviPk = b2.subtract(b1).multiply(2.5)
  .divide(b2.add(b1.multiply(6)).subtract(b3.multiply(7.5)).add(1)).rename('evi_pk');
var savi = b2.subtract(b1).multiply(1.5)
  .divide(b2.add(b1).add(0.5)).rename('savi');
var ndmi = b2.subtract(b6).divide(b2.add(b6)).rename('ndmi');
var nbr = b2.subtract(b7).divide(b2.add(b7)).rename('nbr');
var bsi = b6.add(b4).subtract(b2.add(b1))
  .divide(b6.add(b4).add(b2).add(b1)).rename('bsi');
var albedo = b1.multiply(0.160).add(b2.multiply(0.291)).add(b3.multiply(0.243))
  .add(b4.multiply(0.116)).add(b5.multiply(0.112)).add(b7.multiply(0.081))
  .subtract(0.0015).rename('albedo');
var tcBright = b1.multiply(0.4395).add(b2.multiply(0.5945)).add(b3.multiply(0.2460))
  .add(b4.multiply(0.3918)).add(b5.multiply(0.3506)).add(b6.multiply(0.2136))
  .add(b7.multiply(0.2678)).rename('tc_bright');
var tcGreen = b1.multiply(-0.4064).add(b2.multiply(0.5129)).add(b3.multiply(-0.2744))
  .add(b4.multiply(-0.2893)).add(b5.multiply(0.4882)).add(b6.multiply(-0.0036))
  .add(b7.multiply(-0.4169)).rename('tc_green');
var tcWet = b1.multiply(0.1147).add(b2.multiply(0.2489)).add(b3.multiply(0.2408))
  .add(b4.multiply(0.3132)).add(b5.multiply(-0.3122)).add(b6.multiply(-0.6416))
  .add(b7.multiply(-0.5087)).rename('tc_wet');

var spectralImgs = [ndviPk, eviPk, savi, ndmi, nbr, bsi, albedo,
                    tcBright, tcGreen, tcWet];

// 3.3 地形修正：坡向循环编码 + 地形位置指数 + 相对起伏
var k9 = ee.Kernel.square({radius: 3, units: 'pixels'});
var aspSin = ter.select('aspect').multiply(Math.PI / 180).sin().rename('asp_sin');
var aspCos = ter.select('aspect').multiply(Math.PI / 180).cos().rename('asp_cos');
var tpi = dem.subtract(dem.reduceNeighborhood({
  reducer: ee.Reducer.mean(), kernel: k9
})).rename('tpi');
var relief = dem.reduceNeighborhood({ reducer: ee.Reducer.max(), kernel: k9 })
  .subtract(dem.reduceNeighborhood({ reducer: ee.Reducer.min(), kernel: k9 }))
  .rename('relief');

var terrainEnh = [aspSin, aspCos, tpi, relief];

// 3.4 气候派生（2023 单一年份）
var aetAnn23 = tcAnnSum('aet', 2023).rename('aet_ann23');
var pptAnn23 = tcAnnSum('pr', 2023).rename('ppt_ann23');
var petAnn23 = tcAnnSum('pet', 2023).rename('pet_ann23');
var soilAnn23 = tcAnnMean('soil', 2023).rename('soil_ann23');
var vpdAnn23 = tcAnnMean('vpd', 2023).rename('vpd_ann23');
var aridity23 = pptAnn23.divide(petAnn23).rename('aridity23');

var climateEnh = [aetAnn23, pptAnn23, petAnn23, soilAnn23, vpdAnn23, aridity23];

// 3.5 多年稳定性（2019-2023）
var ndviYears = ee.ImageCollection('MODIS/061/MOD13Q1')
  .filterDate('2019-01-01', '2024-01-01').select('NDVI');
var ndviCV5y = ndviYears.reduce(ee.Reducer.stdDev())
  .divide(ndviYears.mean()).rename('ndvi_cv_5y');
var ndviTrend5y = ndviYears.reduce(ee.Reducer.linearFit())
  .select('scale').rename('ndvi_trend_5y');
var gppAnn23 = ee.ImageCollection('MODIS/061/MOD17A2H')
  .filterDate('2023-01-01', '2024-01-01').select('Gpp').sum().rename('gpp_ann23');

var multiYearImgs = [ndviCV5y, ndviTrend5y, gppAnn23];

var stackEnh = ee.Image.cat([].concat(phenoImgs, spectralImgs, terrainEnh,
  climateEnh, multiYearImgs));

// ---------- 4. 组装与检查 ----------
// 不再拼接 pixelLonLat 的 X/Y 波段：会与样点表的 X/Y 属性列重名，污染导出的坐标列
var stack = (INCLUDE_ENHANCED ? ee.Image.cat([stackBase, stackEnh]) : stackBase)
  .clip(AOI);

print('基座波段数（应为 315）', stackBase.bandNames().size());
if (INCLUDE_ENHANCED) {
  print('增强波段数（应为 37）', stackEnh.bandNames().size());
  print('总波段数（应为 352）', stack.bandNames().size());
}
print('特征波段名', stack.bandNames());

Map.centerObject(AOI, 3);
Map.addLayer(AOI, {color: 'red'}, 'AOI');
Map.addLayer(stack.select(['NDVI220712']), {min: -2000, max: 8000,
  palette: ['white', 'green']}, 'NDVI 2022-07-12');
if (INCLUDE_ENHANCED) {
  Map.addLayer(stack.select(['ph_ndvi_sos']), {min: 60, max: 250,
    palette: ['blue', 'yellow', 'green']}, 'NDVI 生长季始');
}

// ---------- 5. 样点采样导出 ----------
// 输出 CSV 每行 = Index, Region, X, Y, Alliance, Formation, Group, SubFormation,
// num, NRows + 315(或 352) 个特征列
if (POINTS_ASSET) {
  var raw = ee.FeatureCollection(POINTS_ASSET);
  print('样点表总数', raw.size());
  print('样点表属性名', raw.first().propertyNames());
  print('首个样点（核对几何与 X/Y 类型）', raw.first());

  // 直接用资产自带 Point 几何：上传 CSV 时已按 X/Y 建点。
  // 不要再用 ee.Geometry.Point([ee.Number(f.get('X')), ...]) 重建：若 GEE 把
  // X/Y 解析成字符串，会报 "Found type 'List<Object>'"。
  var pts = raw.filterBounds(AOI);
  print('落在 AOI 内的样点', pts.size());

  if (GROUP_PREFIXES.length) {
    var gfs = GROUP_PREFIXES.map(function (p) {
      return ee.Filter.stringStartsWith('Group', p);
    });
    var gf = gfs[0];
    for (var gi = 1; gi < gfs.length; gi++) { gf = ee.Filter.or(gf, gfs[gi]); }
    pts = pts.filter(gf);
    print('限定植被型组后的样点', pts.size());
  }

  var total = pts.size().getInfo();
  print('实际参与采样的样点数', total);

  // 315 波段 × 数千点会超内存，按 BATCH_SIZE 分批，每批一个 CSV 任务
  for (var off = 0; off < total; off += BATCH_SIZE) {
    var k = Math.floor(off / BATCH_SIZE);
    // 必须用 reduceRegions(first) 而不是 sampleRegions：
    // sampleRegions 只要某个波段在该像元被 mask，就把整个点从结果里剔除，
    // 且 API 没有 dropNulls 参数可关闭（官方文档原文："If a pixel contains a
    // masked band value it will be excluded from the sample."）。
    // 12_02 首轮因此静默丢失 4,814 个点（13.7%，荒漠最重）。
    // reduceRegions 对每个输入点都返回一行，缺失波段留空，缺失是否剔除交由下游显式决定。
    var sampled = stack.reduceRegions({
      collection: ee.FeatureCollection(pts.toList(BATCH_SIZE, off)),
      reducer: ee.Reducer.first(),
      scale: SCALE,
      tileScale: 8
    });
    Export.table.toDrive({
      collection: sampled,
      description: 'QTP315_samples_b' + pad2(k),
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'QTP315_samples_b' + pad2(k),
      fileFormat: 'CSV'
    });
  }
  print('已提交导出任务数', Math.ceil(total / BATCH_SIZE));
} else {
  print('请先上传 Samples/upload/EA_sampledata_gee1203.csv 并填写 POINTS_ASSET');
}
