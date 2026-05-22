/**
 * LoRA Dataset Manager - Frontend Application
 * Handles gallery rendering, selection, captioning, export, and training.
 */

// =========================================================================
// State
// =========================================================================
const state = {
    images: [],           // All scanned images
    filtered: [],         // After search filter
    selected: new Set(),  // Set of selected image paths
    currentPage: 1,
    perPage: 60,
    thumbSize: 150,
    viewMode: 'grid',     // 'grid' | 'list'
    lightboxIndex: -1,
    searchQuery: '',
    trainPolling: null,
};

// =========================================================================
// DOM References
// =========================================================================
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const DOM = {
    gallery: $('#gallery'),
    galleryEmpty: $('#gallery-empty'),
    loading: $('#loading-overlay'),
    inputDataDir: $('#input-data-dir'),
    btnScan: $('#btn-scan'),
    btnSelectAll: $('#btn-select-all'),
    btnDeselectAll: $('#btn-deselect-all'),
    btnSelectCaptioned: $('#btn-select-captioned'),
    btnSelectUncaptioned: $('#btn-select-uncaptioned'),
    inputBatchCaption: $('#input-batch-caption'),
    btnBatchCaption: $('#btn-batch-caption'),
    inputExportDir: $('#input-export-dir'),
    btnExport: $('#btn-export'),
    pagination: $('#pagination'),
    sliderThumbSize: $('#slider-thumb-size'),
    inputSearch: $('#input-search'),
    btnViewGrid: $('#btn-view-grid'),
    btnViewList: $('#btn-view-list'),
    statTotal: $('#stat-total'),
    statSelected: $('#stat-selected'),
    statCaptioned: $('#stat-captioned'),
    statSize: $('#stat-size'),
    // Lightbox
    lightbox: $('#lightbox'),
    lightboxImg: $('#lightbox-img'),
    lightboxFilename: $('#lightbox-filename'),
    lightboxCaption: $('#lightbox-caption'),
    lightboxSaveCaption: $('#lightbox-save-caption'),
    lightboxIndex: $('#lightbox-index'),
    lightboxSize: $('#lightbox-size'),
    lightboxClose: $('#lightbox-close'),
    lightboxPrev: $('#lightbox-prev'),
    lightboxNext: $('#lightbox-next'),
    lightboxBackdrop: $('#lightbox-backdrop'),
    // Train
    toggleTrainConfig: $('#toggle-train-config'),
    trainConfigContent: $('#train-config-content'),
    btnTrainStart: $('#btn-train-start'),
    btnTrainStop: $('#btn-train-stop'),
    trainLogsSection: $('#train-logs-section'),
    trainLogs: $('#train-logs'),
    trainStatusBadge: $('#train-status-badge'),
};

// =========================================================================
// Utility
// =========================================================================
function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function showToast(message, type = 'info') {
    const container = $('#toast-container');
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
}

async function api(url, opts = {}) {
    try {
        const res = await fetch(url, opts);
        return await res.json();
    } catch (e) {
        showToast('Lỗi kết nối server: ' + e.message, 'error');
        return null;
    }
}

// =========================================================================
// Scanning
// =========================================================================
async function scanFolder() {
    const dir = DOM.inputDataDir.value.trim();
    if (!dir) {
        showToast('Vui lòng nhập đường dẫn thư mục', 'error');
        return;
    }

    DOM.loading.classList.remove('hidden');
    const data = await api(`/api/scan?dir=${encodeURIComponent(dir)}`);
    DOM.loading.classList.add('hidden');

    if (!data) return;

    state.images = data.images;
    state.selected.clear();
    state.currentPage = 1;
    state.searchQuery = '';
    DOM.inputSearch.value = '';

    applyFilter();
    updateStats(data);
    showToast(`Đã quét ${data.count} ảnh`, 'success');
}

// =========================================================================
// Filtering & Pagination
// =========================================================================
function applyFilter() {
    const q = state.searchQuery.toLowerCase();
    state.filtered = q
        ? state.images.filter(img => img.name.toLowerCase().includes(q))
        : [...state.images];
    state.currentPage = 1;
    renderGallery();
    renderPagination();
}

function getPageImages() {
    const start = (state.currentPage - 1) * state.perPage;
    return state.filtered.slice(start, start + state.perPage);
}

function getTotalPages() {
    return Math.max(1, Math.ceil(state.filtered.length / state.perPage));
}

// =========================================================================
// Gallery Rendering
// =========================================================================
function renderGallery() {
    const images = getPageImages();
    DOM.gallery.innerHTML = '';

    if (images.length === 0) {
        DOM.gallery.innerHTML = `
            <div class="gallery-empty">
                <div class="empty-icon">🖼️</div>
                <p>${state.images.length === 0 
                    ? 'Nhập đường dẫn thư mục và nhấn <strong>Quét</strong> để bắt đầu'
                    : 'Không tìm thấy ảnh phù hợp'}</p>
            </div>`;
        return;
    }

    // Set CSS variable for thumb size
    DOM.gallery.style.setProperty('--thumb-size', state.thumbSize + 'px');

    // Apply view mode class
    DOM.gallery.className = state.viewMode === 'list' ? 'gallery-list' : 'gallery-grid';

    images.forEach((img, i) => {
        const globalIndex = (state.currentPage - 1) * state.perPage + i;
        const isSelected = state.selected.has(img.path);
        const card = document.createElement('div');
        card.className = `gallery-card${isSelected ? ' selected' : ''}`;
        card.style.animationDelay = `${Math.min(i * 0.02, 0.5)}s`;
        card.dataset.path = img.path;
        card.dataset.globalIndex = globalIndex;

        card.innerHTML = `
            <div class="card-image-wrapper">
                <img src="/api/thumbnail?path=${encodeURIComponent(img.path)}" 
                     alt="${img.name}" 
                     loading="lazy">
                <div class="card-checkbox ${isSelected ? 'checked' : ''}" 
                     data-path="${img.path}"></div>
                <div class="card-caption-badge ${img.has_caption ? 'has-caption' : 'no-caption'}">
                    ${img.has_caption ? '✓' : '!'}
                </div>
            </div>
            <div class="card-info">
                <div class="card-name" title="${img.name}">${img.name}</div>
            </div>`;

        // Click checkbox
        const checkbox = card.querySelector('.card-checkbox');
        checkbox.addEventListener('click', (e) => {
            e.stopPropagation();
            toggleSelection(img.path);
        });

        // Click card -> lightbox
        card.addEventListener('click', (e) => {
            if (e.target.closest('.card-checkbox')) return;
            openLightbox(globalIndex);
        });

        DOM.gallery.appendChild(card);
    });
}

// =========================================================================
// Pagination
// =========================================================================
function renderPagination() {
    const total = getTotalPages();
    DOM.pagination.innerHTML = '';

    if (total <= 1) return;

    const addBtn = (label, page, disabled = false, active = false) => {
        const btn = document.createElement('button');
        btn.textContent = label;
        btn.disabled = disabled;
        if (active) btn.classList.add('active');
        btn.addEventListener('click', () => {
            state.currentPage = page;
            renderGallery();
            renderPagination();
            DOM.gallery.scrollTop = 0;
        });
        DOM.pagination.appendChild(btn);
    };

    addBtn('❮', state.currentPage - 1, state.currentPage === 1);

    // Show page numbers (max 7 buttons)
    let startPage = Math.max(1, state.currentPage - 3);
    let endPage = Math.min(total, startPage + 6);
    if (endPage - startPage < 6) startPage = Math.max(1, endPage - 6);

    for (let p = startPage; p <= endPage; p++) {
        addBtn(p, p, false, p === state.currentPage);
    }

    addBtn('❯', state.currentPage + 1, state.currentPage === total);

    // Info
    const info = document.createElement('span');
    info.style.cssText = 'font-size:0.7rem;color:#64748b;margin-left:8px;';
    info.textContent = `${state.filtered.length} ảnh`;
    DOM.pagination.appendChild(info);
}

// =========================================================================
// Selection
// =========================================================================
function toggleSelection(path) {
    if (state.selected.has(path)) {
        state.selected.delete(path);
    } else {
        state.selected.add(path);
    }
    updateCardSelection(path);
    updateSelectionCount();
}

function updateCardSelection(path) {
    const card = DOM.gallery.querySelector(`.gallery-card[data-path="${CSS.escape(path)}"]`);
    if (!card) return;
    const isSelected = state.selected.has(path);
    card.classList.toggle('selected', isSelected);
    card.querySelector('.card-checkbox').classList.toggle('checked', isSelected);
}

function selectAll() {
    state.filtered.forEach(img => state.selected.add(img.path));
    renderGallery();
    updateSelectionCount();
    showToast(`Đã chọn ${state.selected.size} ảnh`, 'info');
}

function deselectAll() {
    state.selected.clear();
    renderGallery();
    updateSelectionCount();
    showToast('Đã bỏ chọn tất cả', 'info');
}

function selectByCaption(hasCaption) {
    state.filtered.forEach(img => {
        if (img.has_caption === hasCaption) state.selected.add(img.path);
    });
    renderGallery();
    updateSelectionCount();
    showToast(`Đã chọn ${state.selected.size} ảnh`, 'info');
}

function updateSelectionCount() {
    DOM.statSelected.textContent = state.selected.size;
}

// =========================================================================
// Stats
// =========================================================================
function updateStats(data) {
    DOM.statTotal.textContent = data.count;
    DOM.statCaptioned.textContent = data.images.filter(i => i.has_caption).length;
    DOM.statSize.textContent = formatBytes(data.total_size);
    DOM.statSelected.textContent = state.selected.size;
}

// =========================================================================
// Lightbox
// =========================================================================
async function openLightbox(globalIndex) {
    state.lightboxIndex = globalIndex;
    const img = state.filtered[globalIndex];
    if (!img) return;

    DOM.lightbox.classList.remove('hidden');
    DOM.lightboxImg.src = `/api/image?path=${encodeURIComponent(img.path)}`;
    DOM.lightboxFilename.textContent = img.name;
    DOM.lightboxIndex.textContent = `${globalIndex + 1} / ${state.filtered.length}`;
    DOM.lightboxSize.textContent = formatBytes(img.size);

    // Load caption
    const data = await api(`/api/caption?path=${encodeURIComponent(img.path)}`);
    DOM.lightboxCaption.value = data ? data.caption : '';

    document.body.style.overflow = 'hidden';
}

function closeLightbox() {
    DOM.lightbox.classList.add('hidden');
    document.body.style.overflow = '';
}

function navigateLightbox(delta) {
    const newIndex = state.lightboxIndex + delta;
    if (newIndex >= 0 && newIndex < state.filtered.length) {
        openLightbox(newIndex);
    }
}

async function saveLightboxCaption() {
    const img = state.filtered[state.lightboxIndex];
    if (!img) return;
    const caption = DOM.lightboxCaption.value;
    const result = await api('/api/caption', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: img.path, caption }),
    });
    if (result && result.ok) {
        img.has_caption = caption.trim() !== '';
        showToast('Đã lưu caption', 'success');
        renderGallery();
        // Update captioned count
        DOM.statCaptioned.textContent = state.images.filter(i => i.has_caption).length;
    }
}

// =========================================================================
// Batch Caption
// =========================================================================
async function batchCaption() {
    if (state.selected.size === 0) {
        showToast('Chưa chọn ảnh nào', 'error');
        return;
    }
    const caption = DOM.inputBatchCaption.value;
    if (!caption.trim()) {
        showToast('Vui lòng nhập caption', 'error');
        return;
    }

    const result = await api('/api/caption/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paths: Array.from(state.selected), caption }),
    });

    if (result && result.ok) {
        // Update local state
        state.images.forEach(img => {
            if (state.selected.has(img.path)) {
                img.has_caption = true;
            }
        });
        renderGallery();
        DOM.statCaptioned.textContent = state.images.filter(i => i.has_caption).length;
        showToast(`Đã gắn caption cho ${result.saved} ảnh`, 'success');
    }
}

// =========================================================================
// Export
// =========================================================================
async function exportDataset() {
    if (state.selected.size === 0) {
        showToast('Chưa chọn ảnh nào để xuất', 'error');
        return;
    }

    const outputDir = DOM.inputExportDir.value.trim() || '';
    const result = await api('/api/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            paths: Array.from(state.selected),
            output_dir: outputDir || undefined,
        }),
    });

    if (result && result.ok) {
        showToast(`Đã xuất ${result.exported} ảnh → ${result.output_dir}`, 'success');
    }
}

// =========================================================================
// Training
// =========================================================================
function getTrainParams() {
    const dir = DOM.inputDataDir.value.trim();
    return {
        train_data_dir: dir,
        output_dir: DOM.inputExportDir.value.trim() || 'outputs/lora-run',
        pretrained_model_name_or_path: $('#cfg-model').value,
        resolution: parseInt($('#cfg-resolution').value),
        train_batch_size: parseInt($('#cfg-batch-size').value),
        gradient_accumulation_steps: parseInt($('#cfg-grad-accum').value),
        num_train_epochs: parseInt($('#cfg-epochs').value),
        learning_rate: parseFloat($('#cfg-lr').value),
        rank: parseInt($('#cfg-rank').value),
        lr_scheduler: $('#cfg-scheduler').value,
        lr_warmup_steps: parseInt($('#cfg-warmup').value),
        mixed_precision: $('#cfg-mixed').value,
        seed: parseInt($('#cfg-seed').value),
        fallback_prompt: $('#cfg-fallback-prompt').value || undefined,
        random_flip: $('#cfg-random-flip').checked,
        gradient_checkpointing: $('#cfg-grad-checkpoint').checked,
        cache_latents: $('#cfg-cache-latents').checked,
        enable_xformers: $('#cfg-xformers').checked,
    };
}

async function startTraining() {
    const params = getTrainParams();
    // Remove undefined keys
    Object.keys(params).forEach(k => params[k] === undefined && delete params[k]);

    DOM.btnTrainStart.disabled = true;
    DOM.btnTrainStop.disabled = false;
    DOM.trainLogsSection.style.display = '';
    DOM.trainLogs.textContent = 'Starting training...\n';

    const result = await api('/api/train/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ params }),
    });

    if (result && result.ok) {
        showToast('Training started!', 'success');
        updateTrainBadge('training');
        startTrainPolling();
    } else {
        DOM.btnTrainStart.disabled = false;
        DOM.btnTrainStop.disabled = true;
        showToast(result?.error || 'Failed to start training', 'error');
    }
}

async function stopTraining() {
    const result = await api('/api/train/stop', { method: 'POST' });
    if (result && result.ok) {
        showToast('Stopping training...', 'info');
        updateTrainBadge('stopping');
    }
}

function startTrainPolling() {
    if (state.trainPolling) clearInterval(state.trainPolling);
    state.trainPolling = setInterval(pollTrainStatus, 1000);
}

async function pollTrainStatus() {
    const data = await api('/api/train/status');
    if (!data) return;

    DOM.trainLogs.textContent = data.log_lines.join('\n');
    DOM.trainLogs.scrollTop = DOM.trainLogs.scrollHeight;
    updateTrainBadge(data.status);

    if (data.status === 'finished' || data.status === 'error' || data.status === 'idle') {
        clearInterval(state.trainPolling);
        state.trainPolling = null;
        DOM.btnTrainStart.disabled = false;
        DOM.btnTrainStop.disabled = true;

        if (data.status === 'finished') {
            showToast('Training hoàn tất!', 'success');
        } else if (data.status === 'error') {
            showToast(`Training lỗi (exit code: ${data.exit_code})`, 'error');
        }
    }
}

function updateTrainBadge(status) {
    DOM.trainStatusBadge.textContent = status;
    DOM.trainStatusBadge.dataset.status = status;
}

// =========================================================================
// Event Bindings
// =========================================================================
function init() {
    // Scan
    DOM.btnScan.addEventListener('click', scanFolder);
    DOM.inputDataDir.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') scanFolder();
    });

    // Selection
    DOM.btnSelectAll.addEventListener('click', selectAll);
    DOM.btnDeselectAll.addEventListener('click', deselectAll);
    DOM.btnSelectCaptioned.addEventListener('click', () => selectByCaption(true));
    DOM.btnSelectUncaptioned.addEventListener('click', () => selectByCaption(false));

    // Batch caption
    DOM.btnBatchCaption.addEventListener('click', batchCaption);

    // Export
    DOM.btnExport.addEventListener('click', exportDataset);

    // Thumb size slider
    DOM.sliderThumbSize.addEventListener('input', (e) => {
        state.thumbSize = parseInt(e.target.value);
        DOM.gallery.style.setProperty('--thumb-size', state.thumbSize + 'px');
    });

    // Search
    DOM.inputSearch.addEventListener('input', (e) => {
        state.searchQuery = e.target.value;
        applyFilter();
    });

    // View toggle
    DOM.btnViewGrid.addEventListener('click', () => {
        state.viewMode = 'grid';
        DOM.btnViewGrid.classList.add('active');
        DOM.btnViewList.classList.remove('active');
        renderGallery();
    });
    DOM.btnViewList.addEventListener('click', () => {
        state.viewMode = 'list';
        DOM.btnViewList.classList.add('active');
        DOM.btnViewGrid.classList.remove('active');
        renderGallery();
    });

    // Lightbox
    DOM.lightboxClose.addEventListener('click', closeLightbox);
    DOM.lightboxBackdrop.addEventListener('click', closeLightbox);
    DOM.lightboxPrev.addEventListener('click', () => navigateLightbox(-1));
    DOM.lightboxNext.addEventListener('click', () => navigateLightbox(1));
    DOM.lightboxSaveCaption.addEventListener('click', saveLightboxCaption);

    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
        if (DOM.lightbox.classList.contains('hidden')) return;
        if (e.key === 'Escape') closeLightbox();
        if (e.key === 'ArrowLeft') navigateLightbox(-1);
        if (e.key === 'ArrowRight') navigateLightbox(1);
    });

    // Training config toggle
    const configSection = DOM.toggleTrainConfig.closest('.collapsible');
    DOM.toggleTrainConfig.addEventListener('click', () => {
        configSection.classList.toggle('collapsed');
    });

    // Training buttons
    DOM.btnTrainStart.addEventListener('click', startTraining);
    DOM.btnTrainStop.addEventListener('click', stopTraining);

    // Auto-scan on load if dir is provided
    if (DOM.inputDataDir.value.trim()) {
        // Small delay to let the page render first
        setTimeout(scanFolder, 300);
    }
}

// =========================================================================
// Boot
// =========================================================================
document.addEventListener('DOMContentLoaded', init);
