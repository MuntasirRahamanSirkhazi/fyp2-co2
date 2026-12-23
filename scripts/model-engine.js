const MODEL_ORDER = ['linear', 'randomForest', 'svr', 'xgboost', 'ann', 'lstm'];
const MODEL_LABELS = {
  linear: 'Linear Regression',
  randomForest: 'Random Forest',
  svr: 'Support Vector Regression',
  xgboost: 'XGBoost',
  ann: 'Artificial Neural Network',
  lstm: 'LSTM'
};

function mean(values) {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function variance(values) {
  const average = mean(values);
  return mean(values.map((value) => (value - average) ** 2));
}

function seededRandom(seed = 17) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function shuffle(values, random) {
  const output = values.slice();
  for (let i = output.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [output[i], output[j]] = [output[j], output[i]];
  }
  return output;
}

function solveLinearSystem(matrix, vector) {
  const n = vector.length;
  const a = matrix.map((row, rowIndex) => row.slice().concat(vector[rowIndex]));
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    if (Math.abs(a[pivot][col]) < 1e-10) a[pivot][col] = 1e-10;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    const divisor = a[col][col];
    for (let j = col; j <= n; j += 1) a[col][j] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = a[row][col];
      for (let j = col; j <= n; j += 1) a[row][j] -= factor * a[col][j];
    }
  }
  return a.map((row) => row[n]);
}

function fitLinear(X, y, ridge = 0.35) {
  const p = X[0].length;
  const augmented = X.map((row) => [1, ...row]);
  const gram = Array.from({ length: p + 1 }, () => Array(p + 1).fill(0));
  const rhs = Array(p + 1).fill(0);
  for (let i = 0; i < augmented.length; i += 1) {
    for (let a = 0; a <= p; a += 1) {
      rhs[a] += augmented[i][a] * y[i];
      for (let b = 0; b <= p; b += 1) gram[a][b] += augmented[i][a] * augmented[i][b];
    }
  }
  for (let i = 1; i <= p; i += 1) gram[i][i] += ridge;
  const weights = solveLinearSystem(gram, rhs);
  return { predict: (row) => weights[0] + row.reduce((sum, value, index) => sum + value * weights[index + 1], 0) };
}

function leaf(value) {
  return { value };
}

function treePredict(tree, row) {
  let node = tree;
  while (node.feature !== undefined) node = row[node.feature] <= node.threshold ? node.left : node.right;
  return node.value;
}

function sampleFeatures(featureCount, desiredCount, random) {
  return shuffle(Array.from({ length: featureCount }, (_, index) => index), random).slice(0, desiredCount);
}

function fitTree(X, y, options = {}, random = seededRandom(5)) {
  const maxDepth = options.maxDepth || 4;
  const minLeaf = options.minLeaf || 5;
  const featureCount = X[0].length;
  const featureSubset = options.featureSubset || featureCount;
  function grow(indices, depth) {
    const values = indices.map((index) => y[index]);
    const nodeMean = mean(values);
    if (depth >= maxDepth || indices.length < minLeaf * 2 || variance(values) < 1e-8) return leaf(nodeMean);
    let best = null;
    const features = sampleFeatures(featureCount, featureSubset, random);
    for (const feature of features) {
      const sorted = indices.slice().sort((a, b) => X[a][feature] - X[b][feature]);
      const prefixSum = [0];
      const prefixSquare = [0];
      for (const index of sorted) {
        prefixSum.push(prefixSum[prefixSum.length - 1] + y[index]);
        prefixSquare.push(prefixSquare[prefixSquare.length - 1] + y[index] ** 2);
      }
      const totalSum = prefixSum[sorted.length];
      const totalSquare = prefixSquare[sorted.length];
      for (let split = minLeaf; split <= sorted.length - minLeaf; split += 1) {
        const current = X[sorted[split - 1]][feature];
        const next = X[sorted[split]][feature];
        if (current === next) continue;
        const leftCount = split;
        const rightCount = sorted.length - split;
        const leftSum = prefixSum[split];
        const rightSum = totalSum - leftSum;
        const leftSse = prefixSquare[split] - (leftSum ** 2 / leftCount);
        const rightSse = (totalSquare - prefixSquare[split]) - (rightSum ** 2 / rightCount);
        const gain = variance(values) * sorted.length - leftSse - rightSse;
        if (!best || gain > best.gain) best = { feature, threshold: (current + next) / 2, gain, sorted, split };
      }
    }
    if (!best || best.gain <= 1e-8) return leaf(nodeMean);
    return {
      feature: best.feature,
      threshold: best.threshold,
      left: grow(best.sorted.slice(0, best.split), depth + 1),
      right: grow(best.sorted.slice(best.split), depth + 1)
    };
  }
  return grow(Array.from({ length: X.length }, (_, index) => index), 0);
}

function fitRandomForest(X, y) {
  const random = seededRandom(41);
  const trees = [];
  const treeCount = 32;
  for (let treeIndex = 0; treeIndex < treeCount; treeIndex += 1) {
    const bootstrap = Array.from({ length: X.length }, () => Math.floor(random() * X.length));
    trees.push(fitTree(bootstrap.map((index) => X[index]), bootstrap.map((index) => y[index]), {
      maxDepth: 7, minLeaf: 5, featureSubset: Math.max(2, Math.ceil(Math.sqrt(X[0].length)))
    }, random));
  }
  return { predict: (row) => mean(trees.map((tree) => treePredict(tree, row))) };
}

function fitXGBoost(X, y) {
  const random = seededRandom(73);
  const base = mean(y);
  const trees = [];
  const learningRate = 0.055;
  const predictions = Array(X.length).fill(base);
  for (let iteration = 0; iteration < 65; iteration += 1) {
    const residual = y.map((value, index) => value - predictions[index]);
    const tree = fitTree(X, residual, { maxDepth: 3, minLeaf: 6, featureSubset: X[0].length }, random);
    trees.push(tree);
    for (let i = 0; i < predictions.length; i += 1) predictions[i] += learningRate * treePredict(tree, X[i]);
  }
  return { predict: (row) => base + trees.reduce((sum, tree) => sum + learningRate * treePredict(tree, row), 0) };
}

function rbf(a, b, gamma) {
  let distance = 0;
  for (let i = 0; i < a.length; i += 1) distance += (a[i] - b[i]) ** 2;
  return Math.exp(-gamma * distance);
}

function fitSVR(X, y) {
  const random = seededRandom(97);
  const centerCount = Math.min(180, X.length);
  const centers = shuffle(Array.from({ length: X.length }, (_, index) => index), random).slice(0, centerCount).map((index) => X[index]);
  const alpha = Array(centerCount).fill(0);
  let bias = mean(y);
  const gamma = 0.18;
  const epsilon = 0.045;
  const learningRate = 0.012;
  const regularization = 0.0007;
  for (let epoch = 0; epoch < 50; epoch += 1) {
    const order = shuffle(Array.from({ length: X.length }, (_, index) => index), random);
    for (const index of order) {
      const kernels = centers.map((center) => rbf(X[index], center, gamma));
      const prediction = bias + alpha.reduce((sum, coefficient, centerIndex) => sum + coefficient * kernels[centerIndex], 0);
      const error = prediction - y[index];
      if (Math.abs(error) > epsilon) {
        const direction = error > 0 ? 1 : -1;
        for (let j = 0; j < alpha.length; j += 1) alpha[j] -= learningRate * (direction * kernels[j] + regularization * alpha[j]);
        bias -= learningRate * direction;
      } else {
        for (let j = 0; j < alpha.length; j += 1) alpha[j] -= learningRate * regularization * alpha[j];
      }
    }
  }
  return { predict: (row) => bias + alpha.reduce((sum, coefficient, index) => sum + coefficient * rbf(row, centers[index], gamma), 0) };
}

function fitANN(X, y) {
  const random = seededRandom(113);
  const inputSize = X[0].length;
  const hiddenOne = 16;
  const hiddenTwo = 8;
  const w1 = Array.from({ length: hiddenOne }, () => Array.from({ length: inputSize }, () => (random() - 0.5) * 0.22));
  const b1 = Array(hiddenOne).fill(0);
  const w2 = Array.from({ length: hiddenTwo }, () => Array.from({ length: hiddenOne }, () => (random() - 0.5) * 0.22));
  const b2 = Array(hiddenTwo).fill(0);
  const w3 = Array.from({ length: hiddenTwo }, () => (random() - 0.5) * 0.22);
  let b3 = 0;
  const forward = (row) => {
    const h1 = w1.map((weights, index) => Math.tanh(weights.reduce((sum, weight, i) => sum + weight * row[i], b1[index])));
    const h2 = w2.map((weights, index) => Math.tanh(weights.reduce((sum, weight, i) => sum + weight * h1[i], b2[index])));
    const output = w3.reduce((sum, weight, index) => sum + weight * h2[index], b3);
    return { h1, h2, output };
  };
  for (let epoch = 0; epoch < 125; epoch += 1) {
    const g1 = Array.from({ length: hiddenOne }, () => Array(inputSize).fill(0));
    const gb1 = Array(hiddenOne).fill(0);
    const g2 = Array.from({ length: hiddenTwo }, () => Array(hiddenOne).fill(0));
    const gb2 = Array(hiddenTwo).fill(0);
    const g3 = Array(hiddenTwo).fill(0);
    let gb3 = 0;
    for (let i = 0; i < X.length; i += 1) {
      const { h1, h2, output } = forward(X[i]);
      const delta3 = (output - y[i]) * 2 / X.length;
      for (let j = 0; j < hiddenTwo; j += 1) g3[j] += delta3 * h2[j];
      gb3 += delta3;
      const delta2 = h2.map((value, j) => delta3 * w3[j] * (1 - value ** 2));
      for (let j = 0; j < hiddenTwo; j += 1) {
        gb2[j] += delta2[j];
        for (let k = 0; k < hiddenOne; k += 1) g2[j][k] += delta2[j] * h1[k];
      }
      const delta1 = h1.map((value, j) => (1 - value ** 2) * delta2.reduce((sum, delta, k) => sum + delta * w2[k][j], 0));
      for (let j = 0; j < hiddenOne; j += 1) {
        gb1[j] += delta1[j];
        for (let k = 0; k < inputSize; k += 1) g1[j][k] += delta1[j] * X[i][k];
      }
    }
    const learningRate = epoch < 40 ? 0.035 : 0.018;
    for (let j = 0; j < hiddenOne; j += 1) {
      b1[j] -= learningRate * gb1[j];
      for (let k = 0; k < inputSize; k += 1) w1[j][k] -= learningRate * g1[j][k];
    }
    for (let j = 0; j < hiddenTwo; j += 1) {
      b2[j] -= learningRate * gb2[j];
      for (let k = 0; k < hiddenOne; k += 1) w2[j][k] -= learningRate * g2[j][k];
      w3[j] -= learningRate * g3[j];
    }
    b3 -= learningRate * gb3;
  }
  return { predict: (row) => forward(row).output };
}

function sigmoid(value) {
  if (value < -30) return 0;
  if (value > 30) return 1;
  return 1 / (1 + Math.exp(-value));
}

function fitLSTM(sequences, inputSize, hiddenSize = 10) {
  const random = seededRandom(151);
  const gates = ['forget', 'input', 'output', 'candidate'];
  const W = {};
  const b = {};
  for (const gate of gates) {
    W[gate] = Array.from({ length: hiddenSize }, () => Array.from({ length: inputSize + hiddenSize }, () => (random() - 0.5) * 0.18));
    b[gate] = Array(hiddenSize).fill(gate === 'forget' ? 0.4 : 0);
  }
  let Wy = Array.from({ length: hiddenSize }, () => (random() - 0.5) * 0.18);
  let by = 0;
  const forward = (sequence) => {
    let h = Array(hiddenSize).fill(0);
    let c = Array(hiddenSize).fill(0);
    const states = [];
    for (const x of sequence) {
      const combined = x.concat(h);
      const f = W.forget.map((weights, j) => sigmoid(weights.reduce((sum, weight, i) => sum + weight * combined[i], b.forget[j])));
      const input = W.input.map((weights, j) => sigmoid(weights.reduce((sum, weight, i) => sum + weight * combined[i], b.input[j])));
      const output = W.output.map((weights, j) => sigmoid(weights.reduce((sum, weight, i) => sum + weight * combined[i], b.output[j])));
      const candidate = W.candidate.map((weights, j) => Math.tanh(weights.reduce((sum, weight, i) => sum + weight * combined[i], b.candidate[j])));
      const previousC = c;
      c = c.map((value, j) => f[j] * value + input[j] * candidate[j]);
      h = h.map((value, j) => output[j] * Math.tanh(c[j]));
      states.push({ x, h, c, previousC, f, input, output, candidate, previousH: states.length ? states[states.length - 1].h : Array(hiddenSize).fill(0) });
    }
    const prediction = by + Wy.reduce((sum, weight, j) => sum + weight * h[j], 0);
    return { states, h, prediction };
  };
  for (let epoch = 0; epoch < 65; epoch += 1) {
    const gradients = {};
    for (const gate of gates) {
      gradients[gate] = Array.from({ length: hiddenSize }, () => Array(inputSize + hiddenSize).fill(0));
      gradients[`${gate}Bias`] = Array(hiddenSize).fill(0);
    }
    const gWy = Array(hiddenSize).fill(0);
    let gby = 0;
    for (const sequence of sequences) {
      const result = forward(sequence.x);
      const dy = 2 * (result.prediction - sequence.y) / sequences.length;
      for (let j = 0; j < hiddenSize; j += 1) gWy[j] += dy * result.h[j];
      gby += dy;
      let dh = Wy.map((weight) => dy * weight);
      let dc = Array(hiddenSize).fill(0);
      for (let t = result.states.length - 1; t >= 0; t -= 1) {
        const state = result.states[t];
        const tanhC = state.c.map((value) => Math.tanh(value));
        const doGate = state.output.map((value, j) => dh[j] * tanhC[j]);
        const dcTotal = state.c.map((value, j) => dc[j] + dh[j] * state.output[j] * (1 - tanhC[j] ** 2));
        const dfGate = state.f.map((value, j) => dcTotal[j] * state.previousC[j]);
        const diGate = state.input.map((value, j) => dcTotal[j] * state.candidate[j]);
        const dgGate = state.candidate.map((value, j) => dcTotal[j] * state.input[j]);
        const gateValues = { forget: dfGate, input: diGate, output: doGate, candidate: dgGate };
        const gateDerivative = {
          forget: state.f.map((value) => value * (1 - value)),
          input: state.input.map((value) => value * (1 - value)),
          output: state.output.map((value) => value * (1 - value)),
          candidate: state.candidate.map((value) => 1 - value ** 2)
        };
        const combined = state.x.concat(state.previousH);
        let dhPrevious = Array(hiddenSize).fill(0);
        for (const gate of gates) {
          for (let j = 0; j < hiddenSize; j += 1) {
            const dz = gateValues[gate][j] * gateDerivative[gate][j];
            gradients[gate][j] = gradients[gate][j].map((value, k) => value + dz * combined[k]);
            gradients[`${gate}Bias`][j] += dz;
            for (let k = 0; k < hiddenSize; k += 1) dhPrevious[k] += dz * W[gate][j][inputSize + k];
          }
        }
        dh = dhPrevious;
        dc = dcTotal.map((value, j) => value * state.f[j]);
      }
    }
    const learningRate = epoch < 20 ? 0.012 : 0.006;
    for (const gate of gates) {
      for (let j = 0; j < hiddenSize; j += 1) {
        b[gate][j] -= learningRate * gradients[`${gate}Bias`][j];
        for (let k = 0; k < inputSize + hiddenSize; k += 1) W[gate][j][k] -= learningRate * gradients[gate][j][k];
      }
    }
    for (let j = 0; j < hiddenSize; j += 1) Wy[j] -= learningRate * gWy[j];
    by -= learningRate * gby;
  }
  return { predict: (sequence) => forward(sequence).prediction };
}

function makeScaler(values) {
  const width = values[0].length;
  const center = Array.from({ length: width }, (_, i) => mean(values.map((row) => row[i])));
  const scale = Array.from({ length: width }, (_, i) => Math.sqrt(variance(values.map((row) => row[i]))) || 1);
  return {
    center,
    scale,
    transform: (row) => row.map((value, i) => (value - center[i]) / scale[i]),
    inverse: (row) => row.map((value, i) => value * scale[i] + center[i])
  };
}

function featureVector(row) {
  return [
    row.year,
    Math.log1p(Math.max(0, row.gdp)),
    Math.log1p(Math.max(0, row.population)),
    Math.log1p(Math.max(0, row.heatElectricity)),
    Math.log1p(Math.max(0, row.transportation)),
    Math.log1p(Math.max(0, row.aviation)),
    Math.log1p(Math.max(0, row.industrial))
  ];
}

function targetValue(row) {
  return Math.log1p(Math.max(0, row.co2));
}

function fromTarget(value, targetScaler) {
  return Math.max(0, Math.expm1(targetScaler.inverse([value])[0]));
}

function buildSequences(rows, featureScaler, targetScaler, targetFilter) {
  const byCode = new Map();
  for (const row of rows) {
    if (!byCode.has(row.code)) byCode.set(row.code, []);
    byCode.get(row.code).push(row);
  }
  const sequences = [];
  for (const countryRows of byCode.values()) {
    countryRows.sort((a, b) => a.year - b.year);
    for (let i = 3; i < countryRows.length; i += 1) {
      const history = countryRows.slice(i - 3, i);
      const target = countryRows[i];
      if (history.every((row, index) => row.year === history[0].year + index) && target.year === history[2].year + 1 && targetFilter(target)) {
        sequences.push({ x: history.map((row) => featureScaler.transform(featureVector(row))), y: targetScaler.transform([targetValue(target)])[0], target });
      }
    }
  }
  return sequences;
}

function metrics(observations) {
  const count = observations.length;
  if (!count) {
    return { mae: null, mse: null, rmse: null, mape: null, r2: null, count: 0 };
  }
  const actual = observations.map((observation) => observation.actual);
  const predicted = observations.map((observation) => observation.predicted);
  const errors = actual.map((value, index) => value - predicted[index]);
  const squaredErrors = errors.map((value) => value ** 2);
  const mae = mean(errors.map((value) => Math.abs(value)));
  const mse = mean(squaredErrors);
  const rmse = Math.sqrt(mse);
  const average = mean(actual);
  const total = actual.reduce((sum, value) => sum + (value - average) ** 2, 0) || 1;
  const r2 = 1 - squaredErrors.reduce((sum, value) => sum + value, 0) / total;
  const nonZeroActual = actual
    .map((value, index) => Math.abs(value) > 1e-8 ? Math.abs(errors[index] / value) : null)
    .filter((value) => value !== null);
  const mape = nonZeroActual.length ? mean(nonZeroActual) * 100 : null;
  return { mae, mse, rmse, mape, r2, count };
}

function extrapolate(rows, field, year) {
  const ordered = rows.slice().sort((a, b) => a.year - b.year).slice(-5);
  if (!ordered.length) return 0;
  if (ordered.length === 1) return Math.max(0, ordered[0][field] || 0);
  const xMean = mean(ordered.map((row) => row.year));
  const yMean = mean(ordered.map((row) => row[field] || 0));
  const denominator = ordered.reduce((sum, row) => sum + (row.year - xMean) ** 2, 0) || 1;
  const slope = ordered.reduce((sum, row) => sum + (row.year - xMean) * ((row[field] || 0) - yMean), 0) / denominator;
  const last = ordered[ordered.length - 1];
  return Math.max(0, (last[field] || 0) + slope * (year - last.year));
}

function makeFutureRow(history, code, country, year) {
  return {
    country,
    code,
    year,
    co2: null,
    gdp: extrapolate(history, 'gdp', year),
    population: extrapolate(history, 'population', year),
    heatElectricity: extrapolate(history, 'heatElectricity', year),
    transportation: extrapolate(history, 'transportation', year),
    aviation: extrapolate(history, 'aviation', year),
    industrial: extrapolate(history, 'industrial', year)
  };
}

function trainSuite(rows) {
  const trainRows = rows.filter((row) => row.year <= 2021);
  const testRows = rows.filter((row) => row.year >= 2022 && row.year <= 2023);
  if (trainRows.length < 20 || testRows.length < 1) throw new Error('Not enough complete rows for a 2013-2023 temporal model split.');
  const rawFeatures = trainRows.map(featureVector);
  const featureScaler = makeScaler(rawFeatures);
  const rawTargets = trainRows.map(targetValue).map((value) => [value]);
  const targetScaler = makeScaler(rawTargets);
  const X = rawFeatures.map((row) => featureScaler.transform(row));
  const y = rawTargets.map((row) => targetScaler.transform(row)[0]);
  const fitted = {
    linear: fitLinear(X, y, 0.4),
    randomForest: fitRandomForest(X, y),
    svr: fitSVR(X, y),
    xgboost: fitXGBoost(X, y),
    ann: fitANN(X, y)
  };
  const lstmTrainSequences = buildSequences(trainRows, featureScaler, targetScaler, (target) => target.year <= 2021);
  const lstm = fitLSTM(lstmTrainSequences, X[0].length, 10);
  const holdoutPredictions = new Map();

  const predictModel = (name, row) => {
    const scaled = featureScaler.transform(featureVector(row));
    return fromTarget(fitted[name].predict(scaled), targetScaler);
  };
  const predictLstm = (history) => {
    if (history.length < 3) return null;
    const sequence = history.slice(-3).map((row) => featureScaler.transform(featureVector(row)));
    return fromTarget(lstm.predict(sequence), targetScaler);
  };

  const modelMetrics = {};
  for (const name of MODEL_ORDER) {
    const observations = [];
    for (const row of testRows) {
      let prediction;
      if (name === 'lstm') {
        const history = rows.filter((candidate) => candidate.code === row.code && candidate.year < row.year).sort((a, b) => a.year - b.year);
        if (history.length < 3 || history[history.length - 1].year !== row.year - 1) continue;
        prediction = predictLstm(history);
      } else {
        prediction = predictModel(name, row);
      }
      if (prediction !== null && Number.isFinite(prediction)) {
        observations.push({ code: row.code, actual: row.co2, predicted: prediction });
        if (!holdoutPredictions.has(row.code)) holdoutPredictions.set(row.code, new Map());
        if (!holdoutPredictions.get(row.code).has(row.year)) holdoutPredictions.get(row.code).set(row.year, {});
        holdoutPredictions.get(row.code).get(row.year)[name] = prediction;
      }
    }
    modelMetrics[name] = metrics(observations);
  }

  const metricDefinitions = [
    { key: 'mae', lowerBetter: true },
    { key: 'mse', lowerBetter: true },
    { key: 'rmse', lowerBetter: true },
    { key: 'mape', lowerBetter: true },
    { key: 'r2', lowerBetter: false }
  ];
  const metricWinners = {};
  const rankTotals = Object.fromEntries(MODEL_ORDER.map((name) => [name, 0]));
  for (const definition of metricDefinitions) {
    const candidates = MODEL_ORDER.filter((name) => Number.isFinite(modelMetrics[name][definition.key]));
    if (!candidates.length) continue;
    const winner = candidates.sort((a, b) => {
      const difference = modelMetrics[a][definition.key] - modelMetrics[b][definition.key];
      return definition.lowerBetter ? difference : -difference;
    })[0];
    metricWinners[definition.key] = { key: winner, label: MODEL_LABELS[winner], value: modelMetrics[winner][definition.key] };
    candidates.forEach((name, index) => { rankTotals[name] += index + 1; });
  }
  const bestModel = MODEL_ORDER.slice().sort((a, b) => rankTotals[a] - rankTotals[b])[0];
  const byCode = new Map();
  for (const row of rows) {
    if (!byCode.has(row.code)) byCode.set(row.code, []);
    byCode.get(row.code).push(row);
  }
  const countries = Array.from(byCode.values()).map((countryRows) => ({ code: countryRows[0].code, country: countryRows[0].country })).sort((a, b) => a.country.localeCompare(b.country));
  const series = {};
  for (const country of countries) {
    const history = byCode.get(country.code).slice().sort((a, b) => a.year - b.year);
    const featureThrough = history.length ? history[history.length - 1].year : null;
    const allRows = history.slice();
    const futureRows = [];
    for (let year = 2024; year <= 2035; year += 1) {
      const future = makeFutureRow(allRows, country.code, country.country, year);
      allRows.push(future);
      futureRows.push(future);
    }
    const points = [];
    for (let year = 2013; year <= 2035; year += 1) {
      const row = allRows.find((candidate) => candidate.year === year);
      const validation = holdoutPredictions.get(country.code)?.get(year) || null;
      const point = { year, actual: row && row.co2 !== null ? row.co2 : null, validation };
      // Actual emissions are shown for history; model forecasts begin in 2024.
      if (row && year >= 2024) {
        for (const name of MODEL_ORDER) point[name] = name === 'lstm' ? null : predictModel(name, row);
      } else {
        for (const name of MODEL_ORDER) point[name] = null;
      }
      points.push(point);
    }
    // LSTM uses a rolling 3-year feature sequence, stepping forward one future year at a time.
    const rolling = history.slice();
    for (const future of futureRows) {
      const prediction = predictLstm(rolling);
      const point = points.find((candidate) => candidate.year === future.year);
      if (point && future.year >= 2024) point.lstm = prediction;
      rolling.push(future);
    }
    series[country.code] = { country: country.country, code: country.code, featureThrough, points };
  }
  return {
    metrics: modelMetrics,
    metricWinners,
    bestModel: { key: bestModel, label: MODEL_LABELS[bestModel] },
    countries,
    series
  };
}

module.exports = { MODEL_ORDER, MODEL_LABELS, trainSuite };
