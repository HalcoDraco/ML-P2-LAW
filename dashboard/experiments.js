'use strict';

{
  const sharedBudgets = [1, 2, 4, 6, 8, 16, 32, 64, 96, 512, 1024];
  const sweeps = [
    {
      title: 'Sudoku difícil',
      model: 'sudoku-hard', length: 180, problems: 128, batch: 64, temperature: 1,
      budgets: [...sharedBudgets, 48, 135, 180, 225].sort((a, b) => a - b),
      reference: 'steps256_T1_n128_bs64_seed1_20261116-164937', referenceSteps: 256,
      metric: 'Coincidencia exacta con la solución completa.',
    },
    {
      title: 'Maze difícil',
      model: 'maze-hard', length: 800, problems: 16, batch: 16, temperature: 1,
      budgets: sharedBudgets,
      reference: 'steps256_T1_n16_bs16_seed1_20261117-131851', referenceSteps: 256,
      metric: 'Cualquier camino mínimo válido cuenta como acierto.',
    },
    {
      title: 'GSM8K',
      model: 'gsm8k-ft50k', length: 512, problems: 32, batch: 4, temperature: 0.1,
      budgets: sharedBudgets,
      reference: 'steps64_T0.1_n32_bs4_seed1_20261116-213135', referenceSteps: 64,
      metric: 'El programa generado debe devolver la respuesta correcta.',
    },
    {
      title: 'Sudoku difícil · segunda semilla',
      model: 'sudoku-hard', length: 180, problems: 128, batch: 64, temperature: 1, seed: 2,
      budgets: [48, 64, 135],
      metric: 'Coincidencia exacta con la solución completa.',
    },
  ];
  const number = new Intl.NumberFormat('es', {maximumFractionDigits: 2});
  const percent = new Intl.NumberFormat('es', {style: 'percent', maximumFractionDigits: 2});
  const container = document.getElementById('sweeps');
  const template = document.getElementById('sweep-template');

  function addRow(rows, steps, length, run, reference = false) {
    const row = rows.insertRow();
    row.classList.toggle('sweep-target', steps === length);
    let label = String(steps);
    if (steps === length) label += ' (N = L)';
    if (reference) label += ' (referencia del ZIP)';
    const stepCell = row.insertCell();
    if (run) {
      const link = document.createElement('a');
      link.href = 'index.html#exp=' + encodeURIComponent(run.id);
      link.textContent = label;
      stepCell.append(link);
    } else {
      stepCell.textContent = label;
    }
    row.insertCell().textContent = number.format(steps / length);
    const accuracy = row.insertCell();
    if (run) {
      const bar = document.createElement('meter');
      bar.min = 0;
      bar.max = 1;
      bar.value = run.accuracy_final;
      bar.setAttribute('aria-hidden', 'true');
      accuracy.append(bar, ' ', percent.format(run.accuracy_final));
    } else {
      accuracy.textContent = 'Pendiente';
    }
    row.insertCell().textContent = run
      ? `${Math.round(run.accuracy_final * run.num_problems)} de ${run.num_problems}`
      : '—';
    row.insertCell().textContent = run?.device ?? '—';
  }

  function renderSweep(index, sweep) {
    const panel = template.content.cloneNode(true);
    const seed = sweep.seed ?? 1;
    const title = panel.querySelector('h2');
    title.id = `sweep-${sweep.model}-seed${seed}`;
    title.textContent = sweep.title;
    panel.querySelector('section').setAttribute('aria-labelledby', title.id);
    panel.querySelector('.sweep-method').textContent =
      `Checkpoint ${sweep.model}, ${sweep.problems} problemas del ZIP, temperatura ${number.format(sweep.temperature)}, semilla ${seed} y lotes de ${sweep.batch}. ${sweep.metric}`;
    const runs = index.experiments.filter(run =>
      run.context_length === sweep.length && run.temperature === sweep.temperature &&
      run.seed === seed && run.num_problems === sweep.problems && run.batch_size === sweep.batch &&
      run.state_update === 'law' && run.init === 'tokens' && Number.isFinite(run.accuracy_final));
    const cpu = runs.filter(run => run.path.startsWith(`${sweep.model}/sweep_n_equals_l_steps`));
    const reference = runs.find(run => run.path === `${sweep.model}/${sweep.reference}`);
    const rows = panel.querySelector('tbody');
    const measured = [];
    for (const steps of sweep.budgets) {
      const run = cpu.find(candidate => candidate.steps === steps);
      addRow(rows, steps, sweep.length, run);
      if (run) measured.push(run);
    }
    if (reference) addRow(rows, sweep.referenceSteps, sweep.length, reference, true);

    const status = panel.querySelector('.sweep-status');
    if (measured.length < sweep.budgets.length) {
      status.textContent = `L = ${sweep.length} tokens. ${measured.length} de ${sweep.budgets.length} ejecuciones disponibles.`;
    } else {
      const best = Math.max(...measured.map(run => run.accuracy_final));
      const winners = measured.filter(run => run.accuracy_final === best).map(run => run.steps);
      status.textContent = winners.length === 1
        ? `L = ${sweep.length} tokens. La mayor exactitud del barrido fue ${percent.format(best)} con N = ${winners[0]}.`
        : `L = ${sweep.length} tokens. Empate en la mayor exactitud del barrido (${percent.format(best)}) con N = ${winners.join(', ')}.`;
    }
    container.append(panel);
  }

  function render(index) {
    container.replaceChildren();
    for (const sweep of sweeps) renderSweep(index, sweep);
  }

  window.LAWDash = {addIndex: render};
  window.addEventListener('DOMContentLoaded', () => {
    if (!container.childElementCount) render({experiments: []});
  });
}
