/**
 * clients/webapp/js/train_dashboard.js — Declarative training dashboard renderer.
 *
 * Renders `page_type: 'training_dashboard'` modules (e.g. `train`) from their
 * structural schema: primary action trigger + parameterized limit-mode modal,
 * live progress bar, and LTTB-decimated Chart.js accuracy graph.
 */

const CHART_COLORS = {
  red: 'rgb(255, 99, 132)',
  blue: 'rgb(54, 162, 235)',
  purple: 'rgb(153, 102, 255)',
  cyan: 'rgb(75, 192, 192)',
};

function largestTriangleThreeBuckets(data, threshold) {
  const dataLength = data.length;
  if (threshold >= dataLength || threshold === 0) return data;

  const sampled = [];
  let sampledIndex = 0;
  const every = (dataLength - 2) / (threshold - 2);
  let a = 0;
  let maxAreaPoint;
  let maxArea;
  let area;
  let nextA;

  sampled[sampledIndex++] = data[a];

  for (let i = 0; i < threshold - 2; i++) {
    let avgX = 0;
    let avgY = 0;
    const avgRangeStart = Math.floor((i + 1) * every) + 1;
    let avgRangeEnd = Math.floor((i + 2) * every) + 1;
    avgRangeEnd = avgRangeEnd < dataLength ? avgRangeEnd : dataLength;
    const avgRangeLength = avgRangeEnd - avgRangeStart;

    for (let j = avgRangeStart; j < avgRangeEnd; j++) {
      avgX += data[j].x;
      avgY += data[j].y;
    }
    avgX /= avgRangeLength;
    avgY /= avgRangeLength;

    const rangeOffs = Math.floor(i * every) + 1;
    const rangeTo = Math.floor((i + 1) * every) + 1;
    const pointAX = data[a].x;
    const pointAY = data[a].y;
    maxArea = area = -1;

    for (let j = rangeOffs; j < rangeTo; j++) {
      area = Math.abs(
        (pointAX - avgX) * (data[j].y - pointAY) -
        (pointAX - data[j].x) * (avgY - pointAY)
      ) * 0.5;
      if (area > maxArea) {
        maxArea = area;
        maxAreaPoint = data[j];
        nextA = j;
      }
    }

    sampled[sampledIndex++] = maxAreaPoint;
    a = nextA;
  }

  sampled[sampledIndex++] = data[dataLength - 1];
  return sampled;
}

export function renderTrainingDashboard({ rootEl, schema, socket }) {
  const dash = schema.dashboard || {};
  const action = dash.primary_action || {};
  const chartSpec = dash.chart || {};
  const events = schema.events || {};

  const container = document.createElement('div');
  container.className = 'block py-6';
  container.style.cssText = 'max-width: 1200px; width: 95%; margin: 0 auto; text-align: justify;';

  // Primary action card
  const formBox = document.createElement('div');
  formBox.className = 'box';
  const startBtn = document.createElement('button');
  startBtn.type = 'button';
  startBtn.id = 'startUniversal';
  startBtn.className = 'button is-primary is-fullwidth';
  startBtn.textContent = action.label || 'Start Training';
  formBox.appendChild(startBtn);
  container.appendChild(formBox);

  // Progress & Chart card
  const chartBox = document.createElement('div');
  chartBox.className = 'box';
  const statusEl = document.createElement('p');
  statusEl.className = 'mb-3';
  statusEl.id = 'fine_tuning_status';
  statusEl.textContent = 'Training status';

  const progressEl = document.createElement('progress');
  progressEl.id = 'fine_tuning_progress';
  progressEl.className = 'progress';
  progressEl.value = 0;
  progressEl.max = 100;

  const canvas = document.createElement('canvas');
  canvas.id = 'chart_loss';

  const descP = document.createElement('p');
  descP.className = 'mt-4';
  descP.textContent = chartSpec.description || '';

  chartBox.append(statusEl, progressEl, canvas, descP);
  container.appendChild(chartBox);
  rootEl.appendChild(container);

  // Initialize Chart.js
  const chart = new window.Chart(canvas, {
    type: 'line',
    data: {
      datasets: [
        {
          label: 'Train accuracy',
          data: [],
          fill: false,
          borderColor: CHART_COLORS.red,
          yAxisID: 'y',
          indexAxis: 'x',
        },
        {
          label: 'Test accuracy',
          data: [],
          fill: false,
          borderColor: CHART_COLORS.blue,
          yAxisID: 'y',
          indexAxis: 'x',
        },
      ],
    },
    options: {
      responsive: true,
      interaction: { mode: 'index', intersect: false },
      stacked: false,
      animation: false,
      plugins: {
        title: { display: true, text: chartSpec.title || 'Train and Test Accuracy' },
        annotation: {
          annotations: [
            {
              type: 'line',
              mode: 'horizontal',
              scaleID: 'y',
              value: 0,
              borderColor: CHART_COLORS.cyan,
              borderWidth: 4,
              borderDash: [5, 5],
              label: { enabled: true, content: 'Baseline' },
            },
            {
              type: 'line',
              mode: 'horizontal',
              scaleID: 'y',
              value: 0,
              borderColor: CHART_COLORS.purple,
              borderWidth: 2,
              borderDash: [10, 4],
              label: { enabled: true, content: 'Best test' },
            },
          ],
        },
      },
      scales: {
        y: { type: 'linear', display: true, position: 'left' },
      },
    },
  });

  // Declarative launch modal (steps vs time budget)
  const modal = document.createElement('div');
  modal.className = 'modal';
  modal.id = 'train_universal_modal';
  modal.innerHTML = `
    <div class="modal-background train-modal-close"></div>
    <div class="modal-card" style="max-width: 480px; width: 95%;">
      <header class="modal-card-head py-4 px-4">
        <p class="modal-card-title"></p>
        <button class="delete train-modal-close" aria-label="close"></button>
      </header>
      <section class="modal-card-body">
        <div class="field">
          <label class="label">Training limit</label>
          <div class="control">
            <label class="radio"><input type="radio" name="train_limit_type" id="train_steps_radio" checked> Number of training steps</label>
          </div>
          <div class="control mt-1">
            <label class="radio"><input type="radio" name="train_limit_type" id="train_budget_radio"> Time budget (starts after data preparation)</label>
          </div>
        </div>
        <div class="field mt-4">
          <label class="label">Training steps</label>
          <div class="control" style="max-width: 160px;">
            <input class="input" id="train_steps_input" type="number" min="1" max="100000" step="100" value="5001">
          </div>
          <p class="help">Number of training epochs to run (default: 5001).</p>
        </div>
        <div class="field mt-4">
          <label class="label">Time budget</label>
          <div class="field has-addons" style="max-width: 280px;">
            <div class="control"><input class="input" id="train_budget_minutes" type="number" min="0" max="1440" step="1" value="10" disabled style="width:90px;"></div>
            <div class="control"><a class="button is-static">min</a></div>
            <div class="control ml-2"><input class="input" id="train_budget_seconds" type="number" min="0" max="59" step="1" value="0" disabled style="width:90px;"></div>
            <div class="control"><a class="button is-static">sec</a></div>
          </div>
          <p class="help">Wall-clock time allowed for the training loop (data gathering is excluded).</p>
        </div>
      </section>
      <footer class="modal-card-foot py-2 px-3 is-justify-content-flex-end">
        <div class="buttons">
          <button class="button is-primary" id="train_universal_confirm"></button>
          <button class="button train-modal-close">Cancel</button>
        </div>
      </footer>
    </div>
  `;
  modal.querySelector('.modal-card-title').textContent = action.modal_title || 'Universal Evaluator Training';
  modal.querySelector('#train_universal_confirm').textContent = action.confirm_label || 'Start Training';
  rootEl.appendChild(modal);

  const stepsRadio = modal.querySelector('#train_steps_radio');
  const budgetRadio = modal.querySelector('#train_budget_radio');
  const stepsInput = modal.querySelector('#train_steps_input');
  const minInput = modal.querySelector('#train_budget_minutes');
  const secInput = modal.querySelector('#train_budget_seconds');

  const syncInputs = () => {
    const useSteps = stepsRadio.checked;
    stepsInput.disabled = !useSteps;
    minInput.disabled = useSteps;
    secInput.disabled = useSteps;
  };
  stepsRadio.addEventListener('change', syncInputs);
  budgetRadio.addEventListener('change', syncInputs);

  startBtn.addEventListener('click', () => {
    stepsRadio.checked = true;
    budgetRadio.checked = false;
    stepsInput.value = '5001';
    minInput.value = '10';
    secInput.value = '0';
    syncInputs();
    modal.classList.add('is-active');
  });

  modal.querySelectorAll('.train-modal-close').forEach((el) => {
    el.addEventListener('click', () => modal.classList.remove('is-active'));
  });

  modal.querySelector('#train_universal_confirm').addEventListener('click', () => {
    const payload = {};
    if (stepsRadio.checked) {
      const steps = parseInt(stepsInput.value, 10);
      if (!steps || steps < 1) { stepsInput.focus(); return; }
      payload.max_steps = steps;
    } else {
      const mins = parseInt(minInput.value, 10) || 0;
      const secs = parseInt(secInput.value, 10) || 0;
      const total = mins * 60 + secs;
      if (total < 1) { minInput.focus(); return; }
      payload.time_budget_seconds = total;
    }
    modal.classList.remove('is-active');
    if (events.start_training) socket.emit(events.start_training, payload);
  });

  // Socket subscriptions
  const requestStatus = () => {
    if (events.get_status) socket.emit(events.get_status);
  };
  if (socket.connected) requestStatus();
  socket.on('connect', requestStatus);

  if (events.status_update) {
    socket.on(events.status_update, (data) => {
      startBtn.disabled = Boolean(data && data.active);
    });
  }

  if (events.train_data) {
    const maxPts = chartSpec.decimation_points || 400;
    socket.on(events.train_data, (data) => {
      if (!data) return;
      const trainHist = data.train_accuracy_hist || [];
      const testHist = data.test_accuracy_hist || [];
      const decTrain = largestTriangleThreeBuckets(trainHist.map((v, i) => ({ x: i, y: v })), maxPts);
      const decTest = largestTriangleThreeBuckets(testHist.map((v, i) => ({ x: i, y: v })), maxPts);
      const bestTest = testHist.reduce((a, b) => (b > a ? b : a), 0);

      chart.data.labels = decTrain.map((p) => p.x);
      chart.data.datasets[0].data = decTrain;
      chart.data.datasets[1].data = decTest;
      chart.options.plugins.annotation.annotations[0].value = data.baseline_accuracy || 0;
      chart.options.plugins.annotation.annotations[1].value = bestTest;
      chart.options.plugins.annotation.annotations[1].label.content = `Best test ${bestTest.toFixed(2)}%`;
      chart.update();

      progressEl.value = data.percent || 0;
      statusEl.textContent = data.status || '';
    });
  }
}
