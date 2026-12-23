const fs = require('fs');
const path = require('path');
const os = require('os');
const { parseCsv, findColumn, number } = require('./csv');
const { trainSuite } = require('./model-engine');

const fileNames = {
  owid: 'owid-co2-data.csv',
  transport: 'co2-emissions-transport.csv',
  aviation: 'annual-co-emissions-from-aviation.csv',
  sector: 'co-emissions-by-sector.csv'
};
const homeDir = process.env.USERPROFILE || os.homedir();
const candidateDirs = process.env.DATA_DIR
  ? [process.env.DATA_DIR]
  : [path.join(homeDir, 'Desktop'), path.join(homeDir, 'Downloads'), path.join(__dirname, '..', 'data')];
const dataDir = candidateDirs.find((candidate) => Object.values(fileNames).every((name) => fs.existsSync(path.join(candidate, name))));
if (!dataDir) {
  throw new Error(`Could not find all four CSV files. Set DATA_DIR to the folder containing: ${Object.values(fileNames).join(', ')}`);
}
const sourceFiles = Object.fromEntries(Object.entries(fileNames).map(([key, name]) => [key, path.join(dataDir, name)]));

function keyedRows(records, codeFieldPattern, yearFieldPattern, valueFields) {
  const map = new Map();
  for (const record of records) {
    const codeField = findColumn(record, codeFieldPattern);
    const yearField = findColumn(record, yearFieldPattern);
    if (!codeField || !yearField) continue;
    const code = record[codeField];
    const year = number(record[yearField]);
    if (!/^[A-Z]{3}$/.test(code || '') || !Number.isInteger(year)) continue;
    const values = {};
    let complete = true;
    for (const [name, matcher] of Object.entries(valueFields)) {
      const field = findColumn(record, matcher);
      values[name] = field ? number(record[field]) : null;
      if (values[name] === null) complete = false;
    }
    if (complete) map.set(`${code}|${year}`, values);
  }
  return map;
}

const owidRows = parseCsv(sourceFiles.owid);
const transportRows = parseCsv(sourceFiles.transport);
const aviationRows = parseCsv(sourceFiles.aviation);
const sectorRows = parseCsv(sourceFiles.sector);

const transport = keyedRows(transportRows, /^Code$/i, /^Year$/i, {
  transportation: /carbon dioxide emissions from transport/i
});
const aviation = keyedRows(aviationRows, /^Code$/i, /^Year$/i, {
  aviation: /annual.*emissions from aviation/i
});
const sector = keyedRows(sectorRows, /^Code$/i, /^Year$/i, {
  heatElectricity: /^Electricity and heat$/i,
  industrial: /^Industry$/i
});

const rows = [];
for (const record of owidRows) {
  const code = record.iso_code;
  const year = number(record.year);
  if (!/^[A-Z]{3}$/.test(code || '') || !Number.isInteger(year) || year < 2013 || year > 2023) continue;
  const co2 = number(record.co2);
  const gdp = number(record.gdp);
  const population = number(record.population);
  const t = transport.get(`${code}|${year}`);
  const a = aviation.get(`${code}|${year}`);
  const s = sector.get(`${code}|${year}`);
  if (co2 === null || gdp === null || population === null || !t || !a || !s) continue;
  rows.push({
    country: record.country,
    code,
    year,
    co2,
    gdp,
    population,
    heatElectricity: s.heatElectricity / 1e6,
    transportation: t.transportation / 1e6,
    aviation: a.aviation / 1e6,
    industrial: s.industrial / 1e6
  });
}

rows.sort((a, b) => a.code.localeCompare(b.code) || a.year - b.year);
const bundle = trainSuite(rows);

// Actual CO2 emissions are shown for the full 2013-2023 history. OWID reports co2 for
// every year (including 2023), even where GDP is missing, so the observed line is complete
// and independent of the feature-complete panel used for training/forecasting.
const actualByCode = new Map();
for (const record of owidRows) {
  const code = record.iso_code;
  const year = number(record.year);
  if (!/^[A-Z]{3}$/.test(code || '') || !Number.isInteger(year) || year < 2013 || year > 2023) continue;
  const co2 = number(record.co2);
  if (co2 === null) continue;
  if (!actualByCode.has(code)) actualByCode.set(code, new Map());
  actualByCode.get(code).set(year, co2);
}
for (const code of Object.keys(bundle.series)) {
  const points = bundle.series[code].points;
  const actualMap = actualByCode.get(code);
  for (const point of points) {
    if (point.year <= 2023) point.actual = actualMap && actualMap.has(point.year) ? actualMap.get(point.year) : null;
  }
}

const output = {
  meta: {
    sources: Object.keys(sourceFiles).map((key) => path.basename(sourceFiles[key])),
    years: { first: 2013, lastActual: 2023, trainThrough: 2021, testFrom: 2022, forecastFrom: 2024, forecastThrough: 2035 },
    featureNames: ['GDP', 'Population', 'Heat & electricity', 'Transportation', 'Aviation', 'Industrial'],
    rowCount: rows.length,
    countryCount: new Set(rows.map((row) => row.code)).size,
    unit: 'million tonnes CO2',
    missingDataPolicy: 'Only country-year rows complete across all four sources are included.',
    evaluation: {
      split: 'time-aware temporal holdout',
      trainWindow: '2013-2021',
      testWindow: '2022-2023',
      metrics: ['MAE', 'MSE', 'RMSE', 'MAPE', 'R2'],
      selectionRule: 'The highlighted model has the best average rank across the five metrics: lower MAE, MSE, RMSE and MAPE are better; higher R2 is better.'
    }
  },
  metrics: bundle.metrics,
  metricWinners: bundle.metricWinners,
  bestModel: bundle.bestModel,
  countries: bundle.countries,
  series: bundle.series
};

fs.mkdirSync(path.join(__dirname, '..', 'public'), { recursive: true });
fs.writeFileSync(path.join(__dirname, '..', 'public', 'data.json'), JSON.stringify(output));
console.log(JSON.stringify({
  rows: output.meta.rowCount,
  countries: output.meta.countryCount,
  bestModel: output.bestModel,
  metrics: output.metrics
}, null, 2));
