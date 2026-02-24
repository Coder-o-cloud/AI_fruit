// ===== DOM Elements =====
const uploadZone = document.getElementById('upload-zone');
const fileInput = document.getElementById('file-input');
const uploadContent = document.getElementById('upload-content');
const previewContainer = document.getElementById('preview-container');
const previewImage = document.getElementById('preview-image');
const detectBtn = document.getElementById('detect-btn');
const clearBtn = document.getElementById('clear-btn');
const loadingOverlay = document.getElementById('loading-overlay');
const resultsSection = document.getElementById('results-section');
const resultsCount = document.getElementById('results-count');
const annotatedImage = document.getElementById('annotated-image');
const fruitCards = document.getElementById('fruit-cards');

// Camera elements
const cameraZone = document.getElementById('camera-zone');
const cameraVideo = document.getElementById('camera-video');
const cameraCanvas = document.getElementById('camera-canvas');
const cameraOverlay = document.getElementById('camera-overlay');
const cameraStatusText = document.getElementById('camera-status-text');
const captureBtn = document.getElementById('capture-btn');
const autoDetectBtn = document.getElementById('auto-detect-btn');
const stopCameraBtn = document.getElementById('stop-camera-btn');
const modeUploadBtn = document.getElementById('mode-upload');
const modeCameraBtn = document.getElementById('mode-camera');

let selectedFile = null;
let cameraStream = null;
let autoDetectInterval = null;
let isAutoDetecting = false;
let isProcessing = false;

// ===== Fruit Emoji Map =====
const fruitEmojis = {
    apple: '🍎', banana: '🍌', orange: '🍊', grape: '🍇', grapes: '🍇',
    strawberry: '🍓', watermelon: '🍉', pineapple: '🍍', mango: '🥭',
    peach: '🍑', cherry: '🍒', lemon: '🍋', pear: '🍐',
    kiwi: '🥝', coconut: '🥥', blueberry: '🫐', avocado: '🥑',
    tomato: '🍅', corn: '🌽', carrot: '🥕', broccoli: '🥦',
    pomegranate: '🍎', capsicum: '🫑', cucumber: '🥒', eggplant: '🍆',
};

function getFruitEmoji(name) {
    const lower = name.toLowerCase();
    for (const [key, emoji] of Object.entries(fruitEmojis)) {
        if (lower.includes(key)) return emoji;
    }
    return '🍀';
}

// ===== Mode Switcher =====
modeUploadBtn.addEventListener('click', () => switchMode('upload'));
modeCameraBtn.addEventListener('click', () => switchMode('camera'));

function switchMode(mode) {
    // Update buttons
    modeUploadBtn.classList.toggle('active', mode === 'upload');
    modeCameraBtn.classList.toggle('active', mode === 'camera');

    if (mode === 'upload') {
        uploadZone.style.display = '';
        cameraZone.style.display = 'none';
        stopCamera();
    } else {
        uploadZone.style.display = 'none';
        cameraZone.style.display = '';
        startCamera();
    }

    // Hide results when switching
    resultsSection.classList.remove('visible');
}

// ===== Camera Functions =====
async function startCamera() {
    cameraStatusText.textContent = 'Requesting camera access...';

    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: 'environment',   // prefer back camera on mobile
                width: { ideal: 1280 },
                height: { ideal: 720 },
            }
        });

        cameraVideo.srcObject = cameraStream;
        await cameraVideo.play();

        cameraStatusText.textContent = 'Camera active — ready to detect';
        cameraOverlay.classList.add('active');

    } catch (err) {
        console.error('Camera error:', err);
        cameraStatusText.textContent = `Camera error: ${err.message}`;
    }
}

function stopCamera() {
    // Stop auto-detect
    stopAutoDetect();

    // Stop stream
    if (cameraStream) {
        cameraStream.getTracks().forEach(t => t.stop());
        cameraStream = null;
    }
    cameraVideo.srcObject = null;
    cameraOverlay.classList.remove('active');
    cameraStatusText.textContent = 'Camera stopped';
}

function captureFrame() {
    if (!cameraStream) return null;

    const w = cameraVideo.videoWidth;
    const h = cameraVideo.videoHeight;
    cameraCanvas.width = w;
    cameraCanvas.height = h;

    const ctx = cameraCanvas.getContext('2d');
    ctx.drawImage(cameraVideo, 0, 0, w, h);

    return new Promise(resolve => {
        cameraCanvas.toBlob(blob => resolve(blob), 'image/jpeg', 0.85);
    });
}

async function captureAndDetect() {
    if (isProcessing) return;
    isProcessing = true;

    const blob = await captureFrame();
    if (!blob) {
        isProcessing = false;
        return;
    }

    // Show loading unless auto-detecting (to avoid flickering)
    if (!isAutoDetecting) {
        loadingOverlay.classList.add('active');
    }
    captureBtn.disabled = true;
    cameraStatusText.textContent = 'Analyzing frame...';

    try {
        const formData = new FormData();
        formData.append('image', blob, 'camera_frame.jpg');

        const response = await fetch('/detect', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) throw new Error(data.error || 'Detection failed');

        displayResults(data);
        cameraStatusText.textContent = `Detected ${data.count} fruit${data.count !== 1 ? 's' : ''}`;

    } catch (error) {
        console.error('Detection error:', error);
        cameraStatusText.textContent = `Error: ${error.message}`;
        if (!isAutoDetecting) {
            alert('Error: ' + error.message);
        }
    } finally {
        loadingOverlay.classList.remove('active');
        captureBtn.disabled = false;
        isProcessing = false;
    }
}

// Auto-detect: captures and detects every 3 seconds
function toggleAutoDetect() {
    if (isAutoDetecting) {
        stopAutoDetect();
    } else {
        startAutoDetect();
    }
}

function startAutoDetect() {
    if (!cameraStream) return;
    isAutoDetecting = true;
    autoDetectBtn.classList.add('active');
    autoDetectBtn.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
            stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>
        </svg>
        Pause
    `;
    cameraStatusText.textContent = 'Auto-detecting every 3s...';

    // Immediate first capture
    captureAndDetect();

    autoDetectInterval = setInterval(() => {
        if (!isProcessing) captureAndDetect();
    }, 3000);
}

function stopAutoDetect() {
    isAutoDetecting = false;
    if (autoDetectInterval) {
        clearInterval(autoDetectInterval);
        autoDetectInterval = null;
    }
    if (autoDetectBtn) {
        autoDetectBtn.classList.remove('active');
        autoDetectBtn.innerHTML = `
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <polygon points="5 3 19 12 5 21 5 3"/>
            </svg>
            Auto Detect
        `;
    }
    if (cameraStream) {
        cameraStatusText.textContent = 'Camera active — ready to detect';
    }
}

// Camera button events
captureBtn.addEventListener('click', () => captureAndDetect());
autoDetectBtn.addEventListener('click', () => toggleAutoDetect());
stopCameraBtn.addEventListener('click', () => {
    stopCamera();
    switchMode('upload');
});

// ===== Upload Zone Events =====
uploadZone.addEventListener('click', () => {
    if (!selectedFile) fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) handleFile(e.target.files[0]);
});

// Drag & Drop
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});

// ===== Handle File Selection =====
function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please select an image file (JPG, PNG, etc.)');
        return;
    }

    selectedFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadContent.style.display = 'none';
        previewContainer.style.display = 'block';
        uploadZone.classList.add('has-image');
        resultsSection.classList.remove('visible');
    };
    reader.readAsDataURL(file);
}

// ===== Clear Selection =====
clearBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    resetUpload();
});

function resetUpload() {
    selectedFile = null;
    fileInput.value = '';
    previewImage.src = '';
    uploadContent.style.display = '';
    previewContainer.style.display = 'none';
    uploadZone.classList.remove('has-image');
    resultsSection.classList.remove('visible');
}

// ===== Detect Button =====
detectBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    if (!selectedFile) return;

    // Show loading
    loadingOverlay.classList.add('active');
    detectBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('image', selectedFile);

        const response = await fetch('/detect', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Detection failed');
        }

        displayResults(data);

    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        loadingOverlay.classList.remove('active');
        detectBtn.disabled = false;
    }
});

// ===== Display Results =====
function displayResults(data) {
    // Update count
    resultsCount.textContent = `${data.count} fruit${data.count !== 1 ? 's' : ''} detected`;

    // Show annotated image
    annotatedImage.src = `data:image/jpeg;base64,${data.annotated_image}`;

    // Build fruit cards
    fruitCards.innerHTML = '';

    if (data.detections.length === 0) {
        fruitCards.innerHTML = `
            <div class="no-results">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <circle cx="11" cy="11" r="8"/>
                    <path d="m21 21-4.35-4.35"/>
                </svg>
                <h3>No fruits detected</h3>
                <p>Try pointing the camera closer to the fruit or uploading a clearer image.</p>
            </div>
        `;
    } else {
        data.detections.forEach((det) => {
            const card = document.createElement('div');
            card.className = 'fruit-card';
            card.innerHTML = `
                <div class="fruit-card-header">
                    <div class="fruit-emoji">${getFruitEmoji(det.name)}</div>
                    <div>
                        <div class="fruit-name">${det.name}</div>
                        <div class="fruit-confidence">${det.confidence}% confidence</div>
                    </div>
                </div>
                <div class="fruit-description">${det.description}</div>
            `;
            fruitCards.appendChild(card);
        });
    }

    // Show results section
    resultsSection.classList.add('visible');

    // Scroll to results (only for non-auto-detect)
    if (!isAutoDetecting) {
        setTimeout(() => {
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);
    }
}

// Cleanup on page unload
window.addEventListener('beforeunload', () => stopCamera());
