'use strict';
const el = (id) => document.getElementById(id);
function setPressed(selector, selected) {
  document
    .querySelectorAll(selector)
    .forEach((button) => button.setAttribute('aria-pressed', button === selected));
}

let selectedScene;

function sceneAsset(record, kind, degrees) {
  const suffix = record.camera === undefined ? '' : '-' + String(degrees).padStart(3, '0');
  return 'assets/scenes/' + record.scene + '/' + kind + suffix + '.webp';
}

const orbitPanels = el('orbit-panels');
const scenePanels = [...orbitPanels.querySelectorAll('[data-panel]')];
let lastAngleControl;

function renderView() {
  const record = selectedScene;
  const fusion = el('support').checked;
  for (const panel of scenePanels) {
    const key = panel.dataset.panel;
    const control = panel.querySelector('input[type=range]');
    const degrees = Number(control.value);
    let kind = key;
    if (key === 'ours') kind = fusion ? 'ours_provenance' : 'ours_anchor';
    const img = panel.querySelector('img');
    const url = sceneAsset(record, kind, degrees);
    if (img.getAttribute('src') !== url) img.src = url;
    img.alt =
      panel.querySelector('figcaption b').textContent +
      ' in ' +
      record.scene +
      ', viewed at ' +
      degrees +
      ' degrees.';
    panel.querySelector('output').value = degrees + '°';
    control.setAttribute('aria-valuetext', degrees + ' degrees');
  }
  const selectionNote =
    record.dataset === 'SQA3D'
      ? 'Selected SQA3D examples have a correct Q3DPress answer and an incorrect DTC answer. '
      : '';
  el('g-caption').textContent =
    selectionNote +
    (fusion
      ? 'Green marks source patches fused into retained groups. The output budget stays at 157 tokens.'
      : '32 input frames · 157 retained tokens per method. The complete RGB-D mesh supplies a shared reference surface.');
  const link = new URL(location.href);
  link.search = '';
  link.searchParams.set('dataset', record.dataset);
  link.searchParams.set('sample', record.sample);
  const angles = scenePanels.map((p) => Number(p.querySelector('input').value));
  if (angles.some((a) => a !== record.camera)) link.searchParams.set('angles', angles.join(','));
  if (el('link-angles').checked) link.searchParams.set('linked', '1');
  if (fusion) link.searchParams.set('fusion', '1');
  link.hash = 'scenes';
  el('scene-link').href = link.href;
}

function setAngle(control, degrees) {
  control.value = degrees;
  lastAngleControl = control;
  if (el('link-angles').checked) {
    for (const panel of scenePanels) panel.querySelector('input').value = degrees;
  }
  renderView();
}

function selectScene(record, button) {
  selectedScene = record;
  setPressed('[data-sample]', button);
  el('scene-question').textContent = record.question;
  el('g-answer').textContent = 'Answer · ' + record.answer;
  el('g-baseline').textContent = 'Prediction · ' + record.dtc;
  el('g-prediction').textContent = 'Prediction · ' + record.ours;
  for (const panel of scenePanels) panel.querySelector('input').value = record.camera ?? 0;
  lastAngleControl = el('angle-full');
  renderView();
  const shelf = el('scene-choices');
  const relative = button.getBoundingClientRect().left - shelf.getBoundingClientRect().left;
  if (relative < 0 || relative + button.offsetWidth > shelf.clientWidth)
    shelf.scrollLeft += relative;
  updateShelf();
}

function selectDataset(button) {
  setPressed('[data-dataset]', button);
  const records = cases.filter((record) => record.dataset === button.dataset.dataset);
  const choices = el('scene-choices');
  const buttons = records.map((record) => {
    const choice = document.createElement('button');
    choice.type = 'button';
    choice.dataset.sample = record.sample;
    choice.setAttribute('aria-controls', 'render-pane');
    const thumbnail = document.createElement('img');
    thumbnail.alt = '';
    thumbnail.loading = 'lazy';
    thumbnail.width = 48;
    thumbnail.height = 48;
    thumbnail.addEventListener(
      'error',
      () => {
        thumbnail.src = sceneAsset(record, 'full', record.camera);
      },
      { once: true },
    );
    thumbnail.src = 'assets/scenes/' + record.scene + '/preview.webp';
    choice.append(thumbnail, document.createTextNode(record.title));
    choice.addEventListener('click', () => {
      selectScene(record, choice);
      if (matchMedia('(max-width: 520px)').matches) {
        el('scene-question').focus({ preventScroll: true });
        el('scene-question').scrollIntoView({ block: 'start' });
      }
    });
    return choice;
  });
  choices.replaceChildren(...buttons);
  choices.scrollLeft = 0;
  selectScene(records[0], buttons[0]);
}
document.querySelectorAll('[data-dataset]').forEach((button) => {
  const size = cases.filter((record) => record.dataset === button.dataset.dataset).length;
  button.textContent = button.dataset.dataset + ' · ' + size;
  button.addEventListener('click', () => {
    if (selectedScene.dataset !== button.dataset.dataset) selectDataset(button);
  });
});
// A horizontal drag advances the camera on the panel where it started.
let orbitDrag;
orbitPanels.addEventListener('pointerdown', (event) => {
  if (
    !event.isPrimary ||
    event.button !== 0 ||
    !event.target.matches('img') ||
    selectedScene.camera === undefined
  )
    return;
  const control = event.target.closest('[data-panel]').querySelector('input');
  orbitDrag = { id: event.pointerId, x: event.clientX, view: Number(control.value) / 45, control };
  orbitPanels.setPointerCapture(event.pointerId);
  orbitPanels.classList.add('dragging');
});
orbitPanels.addEventListener('pointermove', (event) => {
  if (orbitDrag?.id !== event.pointerId) return;
  const steps = Math.round((orbitDrag.x - event.clientX) / 32);
  const view = (((orbitDrag.view + steps) % 8) + 8) % 8;
  const degrees = view * 45;
  if (Number(orbitDrag.control.value) !== degrees) setAngle(orbitDrag.control, degrees);
});
orbitPanels.addEventListener('lostpointercapture', () => {
  orbitDrag = undefined;
  orbitPanels.classList.remove('dragging');
});
for (const panel of scenePanels) {
  const control = panel.querySelector('input');
  control.addEventListener('input', () => setAngle(control, Number(control.value)));
}
el('link-angles').addEventListener('change', () => {
  if (el('link-angles').checked) setAngle(lastAngleControl, Number(lastAngleControl.value));
  else renderView();
});
el('support').addEventListener('change', renderView);
const requested = new URLSearchParams(location.search);
const initialGroup = requested.get('dataset') === 'SQA3D' ? 'SQA3D' : 'ScanQA';
selectDataset(document.querySelector('[data-dataset="' + initialGroup + '"]'));
const initialSample = cases.find(
  (record) => record.dataset === initialGroup && record.sample === requested.get('sample'),
);
if (initialSample) {
  selectScene(
    initialSample,
    document.querySelector('[data-sample="' + initialSample.sample + '"]'),
  );
}

if (initialSample) {
  const angles = (requested.get('angles') || '').split(',');
  if (angles.length === 3 && angles.every((a) => /^(0|45|90|135|180|225|270|315)$/.test(a))) {
    scenePanels.forEach((p, i) => {
      p.querySelector('input').value = angles[i];
    });
  }
  el('support').checked = requested.get('fusion') === '1';
  el('link-angles').checked = requested.get('linked') === '1';
  setAngle(el('angle-full'), Number(el('angle-full').value));
}

function selectEvidenceQuery(button) {
  const key = button.dataset.query;
  const item = evidenceQueries[key];
  el('question').textContent = item.question;
  el('query-ref').textContent = 'Answer · ' + item.answer;
  el('query-dtc').textContent = 'Prediction · ' + item.dtc;
  el('query-ours').textContent = 'Prediction · ' + item.ours;
  el('query-image').src = 'query-demo/assets/' + item.sceneImage;
  el('query-image').alt = 'Q3DPress anchors for the question: ' + item.question;
  setPressed('[data-query]', button);
}
document.querySelectorAll('[data-query]').forEach((button) => {
  button.addEventListener('click', () => selectEvidenceQuery(button));
});
selectEvidenceQuery(document.querySelector('[data-query][aria-pressed="true"]'));

const dialog = el('zoom');
const viewport = dialog.querySelector('.zoomviewport');
document.querySelectorAll('[data-enlarge]').forEach((button) => {
  button.addEventListener('click', () => {
    const label = button.querySelector('img')?.alt || button.getAttribute('aria-label');
    el('zoom-image').src =
      button.dataset.enlarge === 'scene'
        ? button.querySelector('img').src
        : button.dataset.enlarge;
    el('zoom-image').alt = label;
    el('zoom-title').textContent =
      button.dataset.title || button.getAttribute('aria-label').replace(/^Enlarge (the )?/i, '');
    viewport.classList.remove('actual');
    el('zoom-size').setAttribute('aria-pressed', 'false');
    el('zoom-size').textContent = 'Actual size';
    dialog.showModal();
    viewport.scrollTo(0, 0);
  });
});
el('zoom-size').addEventListener('click', () => {
  const actual = viewport.classList.toggle('actual');
  el('zoom-size').setAttribute('aria-pressed', String(actual));
  el('zoom-size').textContent = actual ? 'Fit to screen' : 'Actual size';
});
el('close-zoom').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', (e) => {
  if (e.target === dialog) dialog.close();
});

const film = el('research-film');
const filmStart = el('film-start');
film.controls = false;
filmStart.hidden = false;

filmStart.addEventListener('click', async () => {
  try {
    film.controls = true;
    await film.play();
    film.focus({ preventScroll: true });
  } catch {
    filmStart.hidden = true;
    film.controls = true;
    film.focus();
  }
});
film.addEventListener('play', () => { filmStart.hidden = true; });
film.addEventListener('ended', () => { film.controls = false; filmStart.hidden = false; });

// Local-file browsers can block sibling WebVTT requests. Use the same cues in memory there.
film.addEventListener('loadedmetadata', () => {
  const external = [...film.querySelectorAll('track')];
  const languages = { en: ['English', 2], zh: ['简体中文', 3] };
  const local = location.protocol === 'file:';
  for (const item of external) {
    const internal = [...film.textTracks].find(t =>
      !external.some(e => e.track === t) && t.language.slice(0, 2) === item.srclang &&
      (t.kind === 'subtitles' || t.kind === 'captions'));
    if (internal || local) item.remove();
    if (local && !internal) {
      const [label, column] = languages[item.srclang];
      const track = film.addTextTrack('subtitles', label, item.srclang);
      track.mode = 'hidden';
      for (const cue of JSON.parse(el('offline-film-cues').textContent)) {
        track.addCue(new VTTCue(cue[0], cue[1], cue[column]));
      }
      track.mode = 'disabled';
    }
  }
}, { once: true });


const budgetControls = document.querySelectorAll('[data-budget]');
for (const control of budgetControls) {
  control.addEventListener('click', () => {
    const budget = control.dataset.budget;
    for (const body of document.querySelectorAll('.benchmark-table tbody')) {
      const heading = body.rows[0].textContent;
      body.hidden =
        budget !== 'all' &&
        !heading.includes('Uncompressed') &&
        !heading.includes('· ' + budget + ' retained');
    }
    setPressed('[data-budget]', control);
    el('budget-summary').textContent =
      budget === 'all'
        ? 'All budgets · both backbones'
        : budget + ' and uncompressed · both backbones';
  });
}

function updateShelf() {
  const shelf = el('scene-choices');
  el('shelf-prev').disabled = shelf.scrollLeft <= 1;
  el('shelf-next').disabled = shelf.scrollWidth - shelf.clientWidth - shelf.scrollLeft <= 2;
}
for (const [id, direction] of [
  ['shelf-prev', -1],
  ['shelf-next', 1],
]) {
  el(id).addEventListener('click', () => {
    const shelf = el('scene-choices');
    shelf.scrollBy({ left: direction * Math.max(145, shelf.clientWidth * 0.77) });
  });
}
el('scene-choices').addEventListener('scroll', updateShelf, { passive: true });
window.addEventListener('resize', updateShelf);
const menuLinks = [...document.querySelectorAll('.nav nav a')];
function markSection() {
  const current = menuLinks
    .filter((a) => document.querySelector(a.hash).getBoundingClientRect().top <= innerHeight * 0.35)
    .pop();
  for (const a of menuLinks) {
    if (a === current) a.setAttribute('aria-current', 'location');
    else a.removeAttribute('aria-current');
  }
}
let navFrame = 0;
window.addEventListener(
  'scroll',
  () => {
    if (!navFrame)
      navFrame = requestAnimationFrame(() => {
        navFrame = 0;
        markSection();
      });
  },
  { passive: true },
);
markSection();

// Use the published table itself as the source for every column projection.
for (const block of document.querySelectorAll('.benchmark-table')) {
  const table = block.querySelector('table');
  const select = block.querySelector('select');
  const fullHeader = [...table.tHead.rows[0].cells];
  const subHeader = [...table.tHead.rows[1].cells];
  const groups = fullHeader.map((th) => ({ name: th.textContent.trim(), width: th.colSpan }));
  const columns = groups.flatMap((g) => Array(g.width).fill(g.name));
  select.add(new Option('All tasks', 'all'));
  select.add(new Option('Average & retention', 'Average'));
  groups
    .slice(2, -1)
    .forEach((g) => select.add(new Option(g.name === 'VSI' ? 'VSI-Bench' : g.name, g.name)));
  function displayColumns() {
    const all = select.value === 'all';
    const shown = columns.map((name) => all || name === 'Method' || name === select.value);
    fullHeader.forEach((th, i) => {
      th.hidden = !all && i !== 0 && groups[i].name !== select.value;
    });
    subHeader.forEach((th, i) => {
      th.hidden = !shown[i + 2];
    });
    [...table.querySelectorAll('colgroup')].forEach((col, i) => {
      col.hidden = fullHeader[i].hidden;
    });
    for (const body of table.tBodies) {
      body.rows[0].cells[0].colSpan = shown.filter(Boolean).length;
      [...body.rows].slice(1).forEach((row) =>
        [...row.cells].forEach((c, i) => {
          c.hidden = !shown[i];
        }),
      );
    }
    block.classList.toggle('focused-metrics', !all);
    block.querySelector('.benchmark-scroll').scrollLeft = 0;
  }
  if (matchMedia('(max-width: 620px)').matches) select.value = 'Average';
  select.addEventListener('change', displayColumns);
  displayColumns();
}

el('compact-scene').addEventListener('click', () => {
  const compact = orbitPanels.classList.toggle('compact');
  el('compact-scene').setAttribute('aria-pressed', String(compact));
});

const narrowResults = matchMedia('(max-width: 620px)');
if (narrowResults.matches) document.querySelector('[data-budget="10%"]').click();
for (const button of document.querySelectorAll('[data-plot]')) {
  button.addEventListener('click', () => {
    const src = 'assets/plot-' + button.dataset.plot + '.png';
    setPressed('[data-plot]', button);
    el('selected-plot').src = src;
    el('selected-plot').alt = button.textContent + ' comparison from the paper';
    el('plot-caption').textContent = button.dataset.caption;
    el('plot-zoom').dataset.enlarge = src;
    el('plot-zoom').dataset.title = button.textContent;
  });
}
