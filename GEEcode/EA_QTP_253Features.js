var AOI = ee.Geometry.Rectangle([16.15973, 25.98996, 135.08739, 60.0], null, false);
var YEAR = 2019;
var FOLDER = 'QTP_features';
var ASSET_ID = 'users/your_account/QTP_stack_2019';
var POINTS_ASSET = '';
var CI_ASSET = '';
var EXPORT_IMAGE = false;
var EXPORT_POINTS = false;

var ERA5_M = 'ECMWF/ERA5_LAND/MONTHLY_AGGR';

function pad2(n) { return n < 10 ? '0' + n : '' + n; }
function tagYMD(y, m, d) { return String(y).slice(2) + pad2(m) + pad2(d); }
function tagDOY(y, doy) {
  var d = new Date(Date.UTC(y, 0, doy));
  return tagYMD(d.getUTCFullYear(), d.getUTCMonth() + 1, d.getUTCDate());
}

var DOY16 = [];
for (var d = 1; d <= 353; d += 16) { DOY16.push(d); }

function win(doy) {
  var s = ee.Date.fromYMD(YEAR, 1, 1).advance(doy - 1, 'day');
  return [s, s.advance(16, 'day')];
}

function series8(prefix, colId, band, mode) {
  return DOY16.map(function (doy) {
    var w = win(doy);
    var col = ee.ImageCollection(colId).filterDate(w[0], w[1]).select([band]);
    var img = mode === 'sum' ? col.sum() : col.mean();
    return img.rename(prefix + tagDOY(YEAR, doy));
  });
}

function series16(prefix, colId, band) {
  return DOY16.map(function (doy) {
    var w = win(doy);
    var img = ee.ImageCollection(colId).filterDate(w[0], w[1]).select([band]).first();
    return img.rename(prefix + tagDOY(YEAR, doy));
  });
}

function seriesMonthly(prefix, colId, band, mode, scale) {
  var out = [];
  for (var m = 1; m <= 12; m++) {
    var s = ee.Date.fromYMD(YEAR, m, 1);
    var col = ee.ImageCollection(colId).filterDate(s, s.advance(1, 'month')).select([band]);
    var img = mode === 'sum' ? col.sum() : col.mean();
    if (scale) { img = img.multiply(scale); }
    out.push(img.rename(prefix + tagYMD(YEAR, m, 1)));
  }
  return out;
}

function nearest(colId, dateStr) {
  var t = ee.Date(dateStr).millis();
  return ee.ImageCollection(colId).map(function (i) {
    return i.set('dt', ee.Number(i.get('system:time_start')).subtract(t).abs());
  }).sort('dt').first();
}

var SR_DATES = ['2019-06-02', '2019-07-04', '2019-07-28', '2019-08-29', '2019-09-30'];
var SR_BANDS = ['sur_refl_b01', 'sur_refl_b02', 'sur_refl_b03', 'sur_refl_b04',
                'sur_refl_b05', 'sur_refl_b06', 'sur_refl_b07'];
var srImgs = SR_DATES.map(function (ds) {
  var t = ds.slice(2).replace(/-/g, '');
  var names = SR_BANDS.map(function (b, i) { return 'sr' + t + 'b' + (i + 1); });
  return nearest('MODIS/061/MOD09A1', ds).select(SR_BANDS, names);
});

var dem = ee.Image('USGS/SRTMGL1_003');
var ter = ee.Terrain.products(dem);
var staticImgs = [
  ter.select('aspect').rename('aspect1'),
  dem.rename('dem1'),
  ter.select('slope').rename('slope1')
];

var CI_TAGS = ['170101', '170226', '170415', '170602', '170720', '170914', '171101', '171219'];
var ciImgs = CI_TAGS.map(function (t) {
  if (CI_ASSET) { return ee.Image(CI_ASSET).rename('ci' + t); }
  return ee.Image.constant(0).selfMask().rename('ci' + t);
});

var prImgs = seriesMonthly('pr', ERA5_M, 'total_precipitation_sum', 'sum');
var prYearImgs = [2015, 2016, 2017, 2018, 2019].map(function (y) {
  var s = ee.Date.fromYMD(y, 1, 1);
  var img = ee.ImageCollection(ERA5_M).filterDate(s, s.advance(1, 'year'))
    .select(['total_precipitation_sum']).sum();
  return img.rename('pr' + y);
});

var lstYearImgs = [2015, 2016, 2017, 2018, 2019].map(function (y) {
  var s = ee.Date.fromYMD(y, 1, 1);
  var img = ee.ImageCollection('MODIS/061/MOD11A2').filterDate(s, s.advance(1, 'year'))
    .select(['LST_Day_1km']).mean();
  return img.rename('lst' + y);
});

var parImgs = DOY16.map(function (doy) {
  var w = win(doy);
  var img = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
    .filterDate(w[0], w[1])
    .select(['surface_solar_radiation_downwards_sum']).mean()
    .divide(86400).multiply(0.45);
  return img.rename('par' + tagDOY(YEAR, doy));
});

var imgs = []
  .concat(series8('gpp', 'MODIS/061/MOD17A2H', 'Gpp', 'sum'))
  .concat(srImgs)
  .concat(series8('lai', 'MODIS/061/MOD15A2H', 'Lai', 'mean'))
  .concat(staticImgs)
  .concat(series16('ndvi', 'MODIS/061/MOD13A1', 'NDVI'))
  .concat(seriesMonthly('soil', ERA5_M, 'volumetric_soil_water_layer_1', 'mean', 1000))
  .concat(ciImgs)
  .concat(series16('evi', 'MODIS/061/MOD13A1', 'EVI'))
  .concat(prImgs)
  .concat(prYearImgs)
  .concat(series8('lst', 'MODIS/061/MOD11A2', 'LST_Day_1km', 'mean'))
  .concat(seriesMonthly('aet', 'MODIS/006/MOD16A2', 'ET', 'sum'))
  .concat(series8('npp', 'MODIS/061/MOD17A2H', 'Npp', 'sum'))
  .concat(lstYearImgs)
  .concat(parImgs);

var stack = ee.Image.cat(imgs).clip(AOI);

print('波段总数', stack.bandNames().size());
print('波段名称', stack.bandNames());

Map.centerObject(AOI, 3);
Map.addLayer(AOI, {color: 'red'}, 'AOI');
Map.addLayer(stack.select(['ndvi190117']), {min: -2000, max: 8000, palette: ['white', 'green']}, 'NDVI 示例');

if (EXPORT_IMAGE) {
  Export.image.toAsset({
    image: stack,
    description: 'QTP_stack_2019',
    assetId: ASSET_ID,
    region: AOI,
    scale: 500,
    crs: 'EPSG:4326',
    maxPixels: 1e13
  });
}

if (EXPORT_POINTS && POINTS_ASSET) {
  var pts = ee.FeatureCollection(POINTS_ASSET);
  var sampled = stack.sampleRegions({
    collection: pts,
    properties: ['ClassName'],
    scale: 500,
    geometries: true,
    tileScale: 4
  });
  Export.table.toDrive({
    collection: sampled,
    description: 'QTP_features_points',
    folder: FOLDER,
    fileNamePrefix: 'QTP_features_points',
    fileFormat: 'CSV'
  });
}