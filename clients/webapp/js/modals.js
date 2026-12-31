/**
 * clients/webapp/js/modals.js — Declarative modal builders driven by module UI schemas.
 *
 * Supports:
 *   - Generic form modals (`kind: 'form_modal'`) with text/url/number/checkbox/star_rating,
 *     conditional field enabling (`enabled_when`), and conditional emit routing (`alt_emit_when`).
 *   - File upload modals (`kind: 'file_upload_modal'`) with drag-and-drop (e.g. cookies.txt).
 *   - Remote Servers CRUD modal (`kind: 'remote_servers_panel'`) for Admin server management.
 *   - Recrawl folder modal (`kind: 'recrawl_modal'`) reading `.crawl.yaml` (single or bulk).
 *   - Move selected files modal for Admin batch write actions.
 */
import StarRatingComponent from './components/StarRating.js';

function createModalShell(title, maxWidth = '520px') {
  const modal = document.createElement('div');
  modal.className = 'modal is-active';

  const bg = document.createElement('div');
  bg.className = 'modal-background';

  const card = document.createElement('div');
  card.className = 'modal-card';
  card.style.cssText = `width: 95%; max-width: ${maxWidth};`;

  const head = document.createElement('header');
  head.className = 'modal-card-head py-4 px-4';

  const titleEl = document.createElement('p');
  titleEl.className = 'modal-card-title is-size-5';
  titleEl.textContent = title || '';

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'delete';
  closeBtn.setAttribute('aria-label', 'close');

  head.append(titleEl, closeBtn);

  const body = document.createElement('section');
  body.className = 'modal-card-body';

  const foot = document.createElement('footer');
  foot.className = 'modal-card-foot py-2 px-4 is-justify-content-flex-end';

  card.append(head, body, foot);
  modal.append(bg, card);

  const close = () => {
    modal.remove();
    document.removeEventListener('keydown', onEsc);
  };
  const onEsc = (e) => {
    if (e.key === 'Escape') close();
  };
  bg.addEventListener('click', close);
  closeBtn.addEventListener('click', close);
  document.addEventListener('keydown', onEsc);
  document.body.appendChild(modal);

  return { modal, head, titleEl, body, foot, close };
}

/**
 * Open a declarative form modal from an action descriptor (`kind: 'form_modal'`).
 */
export function openFormModal(actionSpec, { socket }) {
  const { body, foot, close } = createModalShell(actionSpec.modal_title || actionSpec.label);
  const fields = actionSpec.fields || [];
  const fieldControls = {};
  const starValues = {};
  let firstInput = null;

  for (const field of fields) {
    const wrap = document.createElement('div');
    wrap.className = 'field mt-3';

    if (field.type === 'checkbox') {
      const lbl = document.createElement('label');
      lbl.className = 'checkbox';
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.checked = Boolean(field.default);
      input.style.marginRight = '0.45rem';
      lbl.append(input, document.createTextNode(field.label || field.name));
      wrap.appendChild(lbl);
      fieldControls[field.name] = { field, input };
    } else if (field.type === 'star_rating') {
      const lbl = document.createElement('label');
      lbl.className = 'label';
      lbl.textContent = field.label || field.name;
      const mount = document.createElement('div');
      starValues[field.name] = null;
      const star = new StarRatingComponent({
        initialRating: null,
        callback: (val) => { starValues[field.name] = val; },
      });
      mount.appendChild(star.issueNewHtmlComponent({ containerType: 'span', isActive: true }));
      wrap.append(lbl, mount);
      fieldControls[field.name] = { field, input: null };
    } else {
      const lbl = document.createElement('label');
      lbl.className = 'label';
      lbl.textContent = field.label || field.name;
      const ctrl = document.createElement('div');
      ctrl.className = 'control';
      if (field.type === 'number') {
        ctrl.style.maxWidth = '160px';
      }
      const input = document.createElement('input');
      input.className = 'input';
      input.type = field.type || 'text';
      if (field.placeholder) input.placeholder = field.placeholder;
      if (field.default !== undefined && field.default !== null) input.value = String(field.default);
      if (field.min !== undefined) input.min = String(field.min);
      if (field.max !== undefined) input.max = String(field.max);
      if (field.step !== undefined) input.step = String(field.step);
      ctrl.appendChild(input);
      wrap.append(lbl, ctrl);
      if (field.help) {
        const help = document.createElement('p');
        help.className = 'help';
        help.textContent = field.help;
        wrap.appendChild(help);
      }
      fieldControls[field.name] = { field, input };
      if (!firstInput) firstInput = input;
    }

    body.appendChild(wrap);
  }

  // Wire conditional enabling (`enabled_when: '<checkbox_field_name>'`)
  const syncEnabledStates = () => {
    for (const entry of Object.values(fieldControls)) {
      const dep = entry.field.enabled_when;
      if (!dep || !entry.input) continue;
      const parent = fieldControls[dep];
      const on = Boolean(parent && parent.input && parent.input.checked);
      entry.input.disabled = !on;
      if (!on && entry.field.type === 'checkbox') {
        entry.input.checked = false;
      }
    }
  };
  for (const entry of Object.values(fieldControls)) {
    if (entry.field.type === 'checkbox' && entry.input) {
      entry.input.addEventListener('change', syncEnabledStates);
    }
  }
  syncEnabledStates();

  const submit = () => {
    const values = {};
    for (const [name, entry] of Object.entries(fieldControls)) {
      const { field, input } = entry;
      if (field.type === 'star_rating') {
        if (starValues[name] !== null && starValues[name] !== undefined) {
          values[name] = starValues[name];
        }
      } else if (field.type === 'checkbox') {
        values[name] = Boolean(input.checked);
      } else if (field.type === 'number') {
        const parsed = parseFloat(input.value);
        values[name] = Number.isFinite(parsed) ? parsed : field.default;
      } else {
        const trimmed = (input.value || '').trim();
        if (field.required && !trimmed) {
          input.focus();
          return;
        }
        values[name] = trimmed;
      }
    }

    let eventName = actionSpec.emit_event;
    const alt = actionSpec.alt_emit_when;
    const payload = {};

    if (alt && values[alt.field]) {
      eventName = alt.emit_event || eventName;
      const renames = alt.rename_fields || {};
      for (const [k, v] of Object.entries(values)) {
        if (k === alt.field) continue;
        payload[renames[k] || k] = v;
      }
    } else {
      for (const [k, v] of Object.entries(values)) {
        const spec = fieldControls[k]?.field;
        if (alt && (k === alt.field || (spec && spec.enabled_when === alt.field))) {
          continue;
        }
        payload[k] = v;
      }
    }

    close();
    if (eventName) {
      socket.emit(eventName, payload);
    }
  };

  if (firstInput) {
    firstInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        submit();
      }
    });
    setTimeout(() => firstInput.focus(), 40);
  }

  const btns = document.createElement('div');
  btns.className = 'buttons';

  const confirmBtn = document.createElement('button');
  confirmBtn.type = 'button';
  confirmBtn.className = `button is-${actionSpec.confirm_style || 'info'}`;
  confirmBtn.textContent = actionSpec.confirm_label || 'Confirm';
  confirmBtn.addEventListener('click', submit);

  const cancelBtn = document.createElement('button');
  cancelBtn.type = 'button';
  cancelBtn.className = 'button';
  cancelBtn.textContent = 'Cancel';
  cancelBtn.addEventListener('click', close);

  btns.append(confirmBtn, cancelBtn);
  foot.appendChild(btns);
}

/**
 * Open a declarative file-upload modal (e.g. YouTube cookies.txt).
 */
export function openFileUploadModal(actionSpec, { socket, triggerButton = null }) {
  const { body, foot, close } = createModalShell(actionSpec.modal_title || actionSpec.label);

  if (actionSpec.description) {
    const desc = document.createElement('p');
    desc.className = 'mb-3';
    desc.textContent = actionSpec.description;
    body.appendChild(desc);
  }

  if (Array.isArray(actionSpec.steps) && actionSpec.steps.length > 0) {
    const ol = document.createElement('ol');
    ol.className = 'mb-4';
    ol.style.cssText = 'padding-left: 1.25rem; font-size: 0.9rem;';
    for (const step of actionSpec.steps) {
      const li = document.createElement('li');
      li.textContent = step;
      ol.appendChild(li);
    }
    body.appendChild(ol);
  }

  const drop = document.createElement('div');
  drop.className = 'schema-upload-drop';
  drop.innerHTML = '<p><i class="fa-solid fa-file-arrow-up fa-2x" style="color:#999"></i></p>';
  const dropLbl = document.createElement('p');
  dropLbl.className = 'mt-2';
  dropLbl.textContent = actionSpec.drop_label || 'Drop file here or click to browse';
  const fileInput = document.createElement('input');
  fileInput.type = 'file';
  if (actionSpec.accept) fileInput.accept = actionSpec.accept;
  fileInput.style.display = 'none';
  drop.append(dropLbl, fileInput);
  body.appendChild(drop);

  const statusEl = document.createElement('p');
  statusEl.className = 'has-text-centered mt-3 is-size-6';
  statusEl.style.minHeight = '1.4em';
  body.appendChild(statusEl);

  const handleFile = (file) => {
    if (!file) return;
    statusEl.textContent = 'Uploading…';
    const reader = new FileReader();
    reader.onload = () => {
      const payloadKey = actionSpec.payload_key || 'content';
      socket.emit(actionSpec.emit_event, { [payloadKey]: reader.result }, (resp) => {
        statusEl.textContent = '';
        if (resp && resp.ok) {
          const ok = document.createElement('span');
          ok.className = 'has-text-success has-text-weight-semibold';
          ok.textContent = 'Saved successfully.';
          statusEl.appendChild(ok);
          if (triggerButton && actionSpec.success_button_label) {
            triggerButton.textContent = actionSpec.success_button_label;
          }
        } else {
          const err = document.createElement('span');
          err.className = 'has-text-danger';
          err.textContent = 'Error: ' + ((resp && resp.error) || 'Upload failed.');
          statusEl.appendChild(err);
        }
      });
    };
    reader.readAsText(file);
  };

  drop.addEventListener('click', () => fileInput.click());
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('drag-over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('drag-over'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('drag-over');
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length) handleFile(fileInput.files[0]);
  });

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'button';
  closeBtn.textContent = 'Close';
  closeBtn.addEventListener('click', close);
  foot.appendChild(closeBtn);
}

/**
 * Open the Admin-only Remote Servers CRUD modal (`kind: 'remote_servers_panel'`).
 */
export function openRemoteServersModal(actionSpec, { socket, onChanged }) {
  const ev = actionSpec.events || {};
  const { body, foot, close } = createModalShell(actionSpec.label || 'Remote Servers', '680px');

  const intro = document.createElement('p');
  intro.className = 'is-size-7 has-text-grey mb-3';
  intro.innerHTML =
    'Changes here are saved to <code>project_config/config.yaml</code> and shared immediately across all modules ' +
    '(Files, Images, Music, Text, Videos, and Admin folder permissions).';
  body.appendChild(intro);

  const listEl = document.createElement('div');
  listEl.className = 'mb-4';
  body.appendChild(listEl);

  const hr = document.createElement('hr');
  hr.className = 'my-4';
  body.appendChild(hr);

  const formTitleEl = document.createElement('h5');
  formTitleEl.className = 'title is-6 mb-3';
  formTitleEl.textContent = 'Add Remote Server';
  body.appendChild(formTitleEl);

  let editingName = '';
  const DEFAULT_HELP = 'Supported protocols: webdav://, webdavs://, sftp://, smb://, ftp://, ftps://, s3://.';

  const nameField = document.createElement('div');
  nameField.className = 'field';
  nameField.innerHTML = '<label class="label is-small">Server Name</label>';
  const nameInput = document.createElement('input');
  nameInput.className = 'input is-small';
  nameInput.type = 'text';
  nameInput.maxLength = 64;
  nameInput.placeholder = "e.g. Home NAS or Friend's Library";
  nameField.appendChild(nameInput);
  body.appendChild(nameField);

  const urlField = document.createElement('div');
  urlField.className = 'field';
  urlField.innerHTML = '<label class="label is-small">Server URL</label>';
  const urlInput = document.createElement('input');
  urlInput.className = 'input is-small is-family-monospace';
  urlInput.type = 'text';
  urlInput.placeholder = 'webdav://192.168.1.100:6001/';
  const urlHelp = document.createElement('p');
  urlHelp.className = 'help';
  urlHelp.textContent = DEFAULT_HELP;
  urlField.append(urlInput, urlHelp);
  body.appendChild(urlField);

  const statusEl = document.createElement('div');
  statusEl.className = 'is-size-7 mb-3';
  statusEl.style.minHeight = '1.25em';
  body.appendChild(statusEl);

  const btnRow = document.createElement('div');
  btnRow.className = 'buttons are-small';

  const saveBtn = document.createElement('button');
  saveBtn.type = 'button';
  saveBtn.className = 'button is-primary';
  saveBtn.innerHTML = '<span class="icon is-small"><i class="fas fa-plus"></i></span><span>Add Server</span>';

  const testBtn = document.createElement('button');
  testBtn.type = 'button';
  testBtn.className = 'button is-info is-light';
  testBtn.innerHTML = '<span class="icon is-small"><i class="fas fa-plug"></i></span><span>Test Connection</span>';

  const cancelEditBtn = document.createElement('button');
  cancelEditBtn.type = 'button';
  cancelEditBtn.className = 'button is-light';
  cancelEditBtn.textContent = 'Cancel Edit';
  cancelEditBtn.style.display = 'none';

  btnRow.append(saveBtn, testBtn, cancelEditBtn);
  body.appendChild(btnRow);

  const setStatus = (msg, kind = 'info') => {
    statusEl.textContent = msg || '';
    statusEl.className = 'is-size-7 mb-3 ' + (
      kind === 'danger' ? 'has-text-danger' :
      kind === 'success' ? 'has-text-success' :
      'has-text-grey'
    );
  };

  const resetForm = () => {
    editingName = '';
    nameInput.value = '';
    urlInput.value = '';
    formTitleEl.textContent = 'Add Remote Server';
    saveBtn.querySelector('span:last-child').textContent = 'Add Server';
    cancelEditBtn.style.display = 'none';
    urlHelp.textContent = DEFAULT_HELP;
  };

  const startEdit = (srv) => {
    editingName = srv.name;
    nameInput.value = srv.name;
    urlInput.value = srv.display_url;
    formTitleEl.textContent = `Edit Server: ${srv.name}`;
    saveBtn.querySelector('span:last-child').textContent = 'Save Changes';
    cancelEditBtn.style.display = '';
    urlHelp.textContent = srv.has_credentials
      ? 'Credentials are masked. Leave the URL as-is to keep existing credentials, or paste a new full URL to replace them.'
      : DEFAULT_HELP;
    setStatus('');
    nameInput.focus();
  };

  const renderList = (servers) => {
    listEl.innerHTML = '';
    if (!servers || servers.length === 0) {
      const p = document.createElement('p');
      p.className = 'is-size-7 has-text-grey';
      p.textContent = 'No servers configured.';
      listEl.appendChild(p);
      return;
    }

    servers.forEach((srv) => {
      const box = document.createElement('div');
      box.className = 'box p-3 mb-2 is-flex is-align-items-center is-justify-content-space-between';
      box.style.gap = '0.75rem';

      const left = document.createElement('div');
      left.style.minWidth = '0';

      const titleRow = document.createElement('div');
      titleRow.className = 'is-flex is-align-items-center';
      titleRow.style.gap = '0.45rem';

      const dot = document.createElement('span');
      dot.style.cssText = 'display:inline-block; width:9px; height:9px; border-radius:50%; flex-shrink:0;';
      if (srv.is_available === true) {
        dot.style.backgroundColor = '#48c78e';
        dot.title = 'Online';
      } else if (srv.is_available === false) {
        dot.style.backgroundColor = '#f14668';
        dot.title = 'Offline / unreachable';
      } else {
        dot.style.backgroundColor = '#b5b5b5';
        dot.title = 'Status not checked yet';
      }
      titleRow.appendChild(dot);

      const strong = document.createElement('strong');
      strong.textContent = srv.name;
      titleRow.appendChild(strong);

      if (srv.is_local) {
        const tag = document.createElement('span');
        tag.className = 'tag is-light is-small';
        tag.textContent = 'Built-in';
        titleRow.appendChild(tag);
      }
      left.appendChild(titleRow);

      const urlP = document.createElement('p');
      urlP.className = 'is-size-7 is-family-monospace has-text-grey mt-1';
      urlP.style.wordBreak = 'break-all';
      urlP.textContent = srv.display_url;
      left.appendChild(urlP);
      box.appendChild(left);

      const actions = document.createElement('div');
      actions.className = 'buttons are-small mb-0';
      actions.style.flexShrink = '0';

      if (!srv.is_local) {
        const testOne = document.createElement('button');
        testOne.type = 'button';
        testOne.className = 'button is-info is-light';
        testOne.textContent = 'Test';
        testOne.addEventListener('click', () => {
          setStatus(`Testing connection to "${srv.name}"...`, 'info');
          socket.emit(ev.test, { name: srv.name }, (resp) => {
            if (resp && resp.available) setStatus(`${srv.name}: ${resp.message}`, 'success');
            else setStatus(`${srv.name}: ${(resp && resp.error) || 'Connection failed.'}`, 'danger');
            fetchList();
            if (onChanged) onChanged();
          });
        });

        const editBtn = document.createElement('button');
        editBtn.type = 'button';
        editBtn.className = 'button is-light';
        editBtn.textContent = 'Edit';
        editBtn.addEventListener('click', () => startEdit(srv));

        const rmBtn = document.createElement('button');
        rmBtn.type = 'button';
        rmBtn.className = 'button is-danger is-light';
        rmBtn.textContent = 'Remove';
        rmBtn.addEventListener('click', () => {
          if (!confirm(`Remove remote server "${srv.name}" from all modules?`)) return;
          socket.emit(ev.remove, { name: srv.name }, (resp) => {
            if (resp && resp.ok) {
              if (editingName === srv.name) resetForm();
              setStatus(`Removed server "${srv.name}".`, 'success');
              renderList(resp.servers);
              if (onChanged) onChanged();
            } else {
              setStatus((resp && resp.error) || 'Failed to remove server.', 'danger');
            }
          });
        });

        actions.append(testOne, editBtn, rmBtn);
      }

      box.appendChild(actions);
      listEl.appendChild(box);
    });
  };

  const fetchList = () => {
    socket.emit(ev.list, {}, (resp) => {
      if (resp && resp.ok) renderList(resp.servers);
      else setStatus((resp && resp.error) || 'Could not load servers.', 'danger');
    });
  };

  cancelEditBtn.addEventListener('click', () => { resetForm(); setStatus(''); });

  testBtn.addEventListener('click', () => {
    const url = urlInput.value.trim();
    if (!url) { setStatus('Enter a Server URL to test.', 'danger'); return; }
    setStatus('Testing connection...', 'info');
    socket.emit(ev.test, { name: editingName, url }, (resp) => {
      if (resp && resp.available) setStatus(resp.message || 'Connection successful.', 'success');
      else setStatus((resp && resp.error) || 'Connection failed.', 'danger');
    });
  });

  saveBtn.addEventListener('click', () => {
    const name = nameInput.value.trim();
    const url = urlInput.value.trim();
    if (!name || !url) {
      setStatus('Both Server Name and Server URL are required.', 'danger');
      return;
    }
    if (editingName) {
      socket.emit(ev.update, { old_name: editingName, name, url }, (resp) => {
        if (resp && resp.ok) {
          resetForm();
          setStatus(`Updated server "${name}".`, 'success');
          renderList(resp.servers);
          if (onChanged) onChanged();
        } else {
          setStatus((resp && resp.error) || 'Failed to update server.', 'danger');
        }
      });
    } else {
      socket.emit(ev.add, { name, url }, (resp) => {
        if (resp && resp.ok) {
          resetForm();
          setStatus(`Added server "${name}".`, 'success');
          renderList(resp.servers);
          if (onChanged) onChanged();
        } else {
          setStatus((resp && resp.error) || 'Failed to add server.', 'danger');
        }
      });
    }
  });

  const closeFooterBtn = document.createElement('button');
  closeFooterBtn.type = 'button';
  closeFooterBtn.className = 'button is-small';
  closeFooterBtn.textContent = 'Close';
  closeFooterBtn.addEventListener('click', close);
  foot.appendChild(closeFooterBtn);

  fetchList();
}

/**
 * Open a folder recrawl modal (`kind: 'recrawl_modal'`, e.g. WebSearch).
 */
export function openRecrawlModal(actionSpec, folderPath, { socket }) {
  const { body, foot, close } = createModalShell('Recrawl folder');
  let isBulk = false;

  body.innerHTML = `
    <div class="field">
      <label class="label">Folder</label>
      <div class="control"><input class="input" id="schema_recrawl_folder" type="text" readonly></div>
    </div>
    <div class="notification is-info is-light p-3 mt-4 mb-0" id="schema_recrawl_bulk_notice" style="display:none;">
      No <code>.crawl.yaml</code> at this level — will recrawl each sub-site individually:
      <ul class="mt-1 ml-5" id="schema_recrawl_bulk_sites" style="list-style:disc;"></ul>
      <span class="is-size-7 has-text-grey">Delay and max-pages below are applied per site.</span>
    </div>
    <div id="schema_recrawl_single_fields">
      <div class="field mt-4">
        <label class="label">Seed URL</label>
        <div class="control"><input class="input" id="schema_recrawl_url" type="url" placeholder="https://example.com"></div>
        <p class="help">Read from <code>.crawl.yaml</code>. Pages whose content hasn&rsquo;t changed are skipped.</p>
      </div>
      <div class="field mt-4">
        <label class="checkbox">
          <input type="checkbox" id="schema_recrawl_sublinks_cb"> Crawl only sublinks (pages under this URL path)
        </label>
      </div>
    </div>
    <div class="field mt-4">
      <label class="label">Crawl delay (seconds)</label>
      <div class="control" style="max-width:150px;">
        <input class="input" id="schema_recrawl_delay" type="number" min="0.5" max="60" step="0.5" value="0.5">
      </div>
    </div>
    <div class="field mt-4">
      <label class="label">Max pages to visit</label>
      <div class="control" style="max-width:150px;">
        <input class="input" id="schema_recrawl_max_pages" type="number" min="1" max="100000" step="1" value="300">
      </div>
    </div>
  `;

  const folderInput = body.querySelector('#schema_recrawl_folder');
  const bulkNotice = body.querySelector('#schema_recrawl_bulk_notice');
  const bulkList = body.querySelector('#schema_recrawl_bulk_sites');
  const singleFields = body.querySelector('#schema_recrawl_single_fields');
  const urlInput = body.querySelector('#schema_recrawl_url');
  const sublinksCb = body.querySelector('#schema_recrawl_sublinks_cb');
  const delayInput = body.querySelector('#schema_recrawl_delay');
  const maxInput = body.querySelector('#schema_recrawl_max_pages');
  folderInput.value = folderPath || '/';

  if (actionSpec.read_event) {
    socket.emit(actionSpec.read_event, { path: folderPath }, (conf) => {
      if (!conf) return;
      if (conf.mode === 'bulk') {
        isBulk = true;
        singleFields.style.display = 'none';
        bulkNotice.style.display = '';
        bulkList.textContent = '';
        (conf.sites || []).forEach((s) => {
          const li = document.createElement('li');
          li.textContent = String(s);
          bulkList.appendChild(li);
        });
        return;
      }
      if (conf.seed_url) urlInput.value = conf.seed_url;
      if (conf.sublinks_only !== undefined) sublinksCb.checked = !!conf.sublinks_only;
      if (conf.crawl_delay !== undefined) delayInput.value = conf.crawl_delay;
      if (conf.max_pages !== undefined) maxInput.value = conf.max_pages;
      setTimeout(() => urlInput.focus(), 50);
    });
  }

  const btns = document.createElement('div');
  btns.className = 'buttons';
  const confirmBtn = document.createElement('button');
  confirmBtn.type = 'button';
  confirmBtn.className = 'button is-link';
  confirmBtn.textContent = 'Recrawl';
  confirmBtn.addEventListener('click', () => {
    const payload = {
      path: folderInput.value.trim(),
      crawl_delay: parseFloat(delayInput.value) || 0.5,
      max_pages: parseInt(maxInput.value, 10) || 300,
    };
    if (!isBulk) {
      payload.url = urlInput.value.trim();
      payload.sublinks_only = sublinksCb.checked;
    }
    close();
    socket.emit(actionSpec.submit_event, payload, (resp) => {
      if (resp && resp.error) alert('Recrawl error: ' + resp.error);
    });
  });

  const cancelBtn = document.createElement('button');
  cancelBtn.type = 'button';
  cancelBtn.className = 'button';
  cancelBtn.textContent = 'Cancel';
  cancelBtn.addEventListener('click', close);

  btns.append(confirmBtn, cancelBtn);
  foot.appendChild(btns);
}

/**
 * Open the Admin-only Move Files modal for batch selection.
 */
export function openMoveFilesModal({ socket, moveEvent, files }) {
  const { body, foot, close } = createModalShell('Move files');
  const field = document.createElement('div');
  field.className = 'field';
  field.innerHTML = '<label class="label">Path to the destination folder</label>';
  const input = document.createElement('input');
  input.className = 'input';
  input.type = 'text';
  input.placeholder = 'e.g. osfs:///mnt/media/images/Archive';
  field.appendChild(input);

  const note = document.createElement('p');
  note.className = 'has-text-info is-size-7 mt-3';
  note.textContent = 'If a file with the same name already exists in the destination folder, the moved file will be given a numeric suffix.';

  body.append(field, note);
  setTimeout(() => input.focus(), 40);

  const confirm = () => {
    const target = input.value.trim();
    if (!target) { input.focus(); return; }
    close();
    socket.emit(moveEvent, { files: Array.from(files), target_folder: target });
  };
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); confirm(); }
  });

  const btns = document.createElement('div');
  btns.className = 'buttons';
  const okBtn = document.createElement('button');
  okBtn.type = 'button';
  okBtn.className = 'button is-info';
  okBtn.textContent = 'Move';
  okBtn.addEventListener('click', confirm);

  const cancelBtn = document.createElement('button');
  cancelBtn.type = 'button';
  cancelBtn.className = 'button';
  cancelBtn.textContent = 'Cancel';
  cancelBtn.addEventListener('click', close);

  btns.append(okBtn, cancelBtn);
  foot.appendChild(btns);
}
