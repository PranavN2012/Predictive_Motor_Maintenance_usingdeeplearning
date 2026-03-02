/**
 * Predictive Maintenance Dashboard - Frontend JavaScript
 * WebSocket connection, real-time updates, and UI management
 */

// =============================================================================
// Configuration
// =============================================================================
const CONFIG = {
    wsReconnectDelay: 3000,
    maxLogEntries: 50,
    chartMaxPoints: 60,  // 60 points = 12 seconds at 5Hz
    gaugeAnimationDuration: 500,
    voltageMax: 25,
    currentMax: 5,
    vibrationMax: 10,
    isoLimit: 4.5
};

// =============================================================================
// State
// =============================================================================
let ws = null;
let degradationChart = null;
let degradationData = [];
let isConnected = false;

// =============================================================================
// DOM Elements
// =============================================================================
const elements = {
    connectionStatus: document.getElementById('connectionStatus'),
    voltageValue: document.getElementById('voltageValue'),
    currentValue: document.getElementById('currentValue'),
    vibrationValue: document.getElementById('vibrationValue'),
    aiConfidence: document.getElementById('aiConfidence'),
    reconError: document.getElementById('reconError'),
    aiConfidenceBar: document.getElementById('aiConfidenceBar'),
    degradationValue: document.getElementById('degradationValue'),
    degradationIndicator: document.getElementById('degradationIndicator'),
    vibrationVsLimit: document.getElementById('vibrationVsLimit'),
    safetyBar: document.getElementById('safetyBar'),
    layer1: document.getElementById('layer1'),
    layer1Status: document.getElementById('layer1Status'),
    layer15: document.getElementById('layer15'),
    layer15Status: document.getElementById('layer15Status'),
    layer2: document.getElementById('layer2'),
    layer2Status: document.getElementById('layer2Status'),
    motorSpeedDisplay: document.getElementById('motorSpeedDisplay'),
    speedSlider: document.getElementById('speedSlider'),
    motorState: document.getElementById('motorState'),
    btnStart: document.getElementById('btnStart'),
    btnStop: document.getElementById('btnStop'),
    btnEmergency: document.getElementById('btnEmergency'),
    btnClearLog: document.getElementById('btnClearLog'),
    logContainer: document.getElementById('logContainer'),
    systemTime: document.getElementById('systemTime')
};

// =============================================================================
// WebSocket Connection
// =============================================================================
function connectWebSocket() {
    const wsUrl = `ws://${window.location.hostname}/ws`;
    console.log(`[WS] Connecting to ${wsUrl}`);

    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        console.log('[WS] Connected');
        setConnectionStatus(true);
        addLog('info', 'Connected to ESP32');
    };

    ws.onclose = () => {
        console.log('[WS] Disconnected');
        setConnectionStatus(false);
        addLog('warning', 'Connection lost. Reconnecting...');
        setTimeout(connectWebSocket, CONFIG.wsReconnectDelay);
    };

    ws.onerror = (error) => {
        console.error('[WS] Error:', error);
    };

    ws.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            handleUpdate(data);
        } catch (e) {
            console.error('[WS] Parse error:', e);
        }
    };
}

function setConnectionStatus(connected) {
    isConnected = connected;
    const statusDot = elements.connectionStatus.querySelector('.status-dot');
    const statusText = elements.connectionStatus.querySelector('span:last-child');

    if (connected) {
        statusDot.classList.remove('disconnected');
        statusDot.classList.add('connected');
        statusText.textContent = 'Connected';
    } else {
        statusDot.classList.remove('connected');
        statusDot.classList.add('disconnected');
        statusText.textContent = 'Disconnected';
    }
}

// =============================================================================
// Data Handling
// =============================================================================
function handleUpdate(data) {
    // Update sensor gauges
    if (data.sensors) {
        updateGauge('voltage', data.sensors.voltage, CONFIG.voltageMax);
        updateGauge('current', data.sensors.current, CONFIG.currentMax);
        updateGauge('vibration', data.sensors.vibration, CONFIG.vibrationMax);

        elements.voltageValue.textContent = data.sensors.voltage.toFixed(2);
        elements.currentValue.textContent = data.sensors.current.toFixed(2);
        elements.vibrationValue.textContent = data.sensors.vibration.toFixed(2);
    }

    // Update protection layers
    if (data.protection) {
        updateLayer1(data.protection.layer1);
        updateLayer15(data.protection.layer15);
        updateLayer2(data.protection.layer2);

        // Update degradation chart
        if (data.protection.layer15) {
            addDegradationPoint(data.protection.layer15.degradation);
        }
    }

    // Update motor status
    if (data.motor !== undefined) {
        updateMotorDisplay(data.motor);
    }

    // Handle system state
    if (data.state) {
        updateSystemState(data.state);
    }

    // Handle events/anomalies
    if (data.event) {
        addLog(data.event.type, data.event.message);
    }
}

// =============================================================================
// Gauge Updates
// =============================================================================
function updateGauge(type, value, max) {
    const percent = Math.min(value / max, 1);
    const circumference = 339.292; // 2 * PI * 54
    const offset = circumference * (1 - percent);

    const gauge = document.querySelector(`#${type}Gauge .gauge-fill`);
    if (gauge) {
        gauge.style.strokeDashoffset = offset;
    }
}

// =============================================================================
// Layer Updates
// =============================================================================
function updateLayer1(layer1Data) {
    if (!layer1Data) return;

    const confidence = layer1Data.confidence * 100;
    elements.aiConfidence.textContent = `${confidence.toFixed(0)}%`;
    elements.reconError.textContent = layer1Data.reconstructionError.toFixed(4);
    elements.aiConfidenceBar.style.width = `${confidence}%`;

    // Update status
    const status = layer1Data.anomaly ? 'ANOMALY' : 'NORMAL';
    elements.layer1Status.textContent = status;

    // Update layer styling
    elements.layer1.classList.remove('optimal', 'warning', 'critical');
    if (layer1Data.anomaly) {
        elements.layer1.classList.add('warning');
    } else {
        elements.layer1.classList.add('optimal');
    }
}

function updateLayer15(layer15Data) {
    if (!layer15Data) return;

    const degradation = layer15Data.degradation;
    elements.degradationValue.textContent = `${degradation.toFixed(1)}%`;

    // Update indicator position (0-100%)
    const indicatorPos = Math.min(degradation, 100);
    elements.degradationIndicator.style.left = `${indicatorPos}%`;

    // Update status
    let status = 'OPTIMAL';
    elements.layer15.classList.remove('optimal', 'warning', 'critical');

    if (degradation > 80) {
        status = 'CRITICAL';
        elements.layer15.classList.add('critical');
    } else if (degradation > 50) {
        status = 'WARNING';
        elements.layer15.classList.add('warning');
    } else {
        elements.layer15.classList.add('optimal');
    }

    elements.layer15Status.textContent = status;
}

function updateLayer2(layer2Data) {
    if (!layer2Data) return;

    const vibration = layer2Data.vibration;
    elements.vibrationVsLimit.textContent = vibration.toFixed(2);

    // Safety bar (percentage of ISO limit)
    const safetyPercent = Math.min((vibration / CONFIG.isoLimit) * 100, 100);
    elements.safetyBar.style.width = `${safetyPercent}%`;

    // Update status
    const triggered = layer2Data.triggered;
    elements.layer2Status.textContent = triggered ? 'TRIGGERED' : 'OK';

    elements.layer2.classList.remove('optimal', 'warning', 'critical');
    if (triggered) {
        elements.layer2.classList.add('critical');
    } else if (safetyPercent > 80) {
        elements.layer2.classList.add('warning');
    } else {
        elements.layer2.classList.add('optimal');
    }
}

// =============================================================================
// Motor Control
// =============================================================================
function updateMotorDisplay(speedPercent) {
    elements.motorSpeedDisplay.textContent = Math.round(speedPercent);
    elements.speedSlider.value = speedPercent;

    if (speedPercent > 0) {
        elements.motorState.textContent = 'RUNNING';
        elements.motorState.style.color = '#10b981';
    } else {
        elements.motorState.textContent = 'STOPPED';
        elements.motorState.style.color = '#a0a0b0';
    }
}

function sendMotorCommand(command, value = null) {
    if (!isConnected) {
        addLog('warning', 'Cannot send command - not connected');
        return;
    }

    const msg = { cmd: command };
    if (value !== null) {
        msg.value = value;
    }

    ws.send(JSON.stringify(msg));
    console.log('[WS] Sent:', msg);
}

function updateSystemState(state) {
    elements.motorState.textContent = state;

    switch (state) {
        case 'RUNNING':
            elements.motorState.style.color = '#10b981';
            break;
        case 'WARNING':
            elements.motorState.style.color = '#f59e0b';
            break;
        case 'CRITICAL':
        case 'STOPPED':
            elements.motorState.style.color = '#ef4444';
            break;
        default:
            elements.motorState.style.color = '#a0a0b0';
    }
}

// =============================================================================
// Degradation Chart
// =============================================================================
function initDegradationChart() {
    const ctx = document.getElementById('degradationChart').getContext('2d');

    degradationChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Degradation %',
                data: [],
                borderColor: '#a855f7',
                backgroundColor: 'rgba(168, 85, 247, 0.1)',
                borderWidth: 2,
                fill: true,
                tension: 0.4,
                pointRadius: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: {
                duration: 0
            },
            plugins: {
                legend: {
                    display: false
                }
            },
            scales: {
                x: {
                    display: false
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)'
                    },
                    ticks: {
                        color: '#606070',
                        callback: (value) => `${value}%`
                    }
                }
            }
        }
    });
}

function addDegradationPoint(value) {
    const now = new Date().toLocaleTimeString();

    degradationChart.data.labels.push(now);
    degradationChart.data.datasets[0].data.push(value);

    // Keep only last N points
    if (degradationChart.data.labels.length > CONFIG.chartMaxPoints) {
        degradationChart.data.labels.shift();
        degradationChart.data.datasets[0].data.shift();
    }

    degradationChart.update('none');
}

// =============================================================================
// Event Log
// =============================================================================
function addLog(type, message) {
    const now = new Date().toLocaleTimeString();
    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    entry.innerHTML = `
        <span class="log-time">${now}</span>
        <span class="log-message">${message}</span>
    `;

    // Add to top
    elements.logContainer.insertBefore(entry, elements.logContainer.firstChild);

    // Limit entries
    while (elements.logContainer.children.length > CONFIG.maxLogEntries) {
        elements.logContainer.removeChild(elements.logContainer.lastChild);
    }
}

function clearLog() {
    elements.logContainer.innerHTML = '';
    addLog('info', 'Log cleared');
}

// =============================================================================
// System Time Update
// =============================================================================
function updateSystemTime() {
    elements.systemTime.textContent = new Date().toLocaleTimeString();
}

// =============================================================================
// Event Listeners
// =============================================================================
function setupEventListeners() {
    // Speed slider
    elements.speedSlider.addEventListener('input', (e) => {
        elements.motorSpeedDisplay.textContent = e.target.value;
    });

    elements.speedSlider.addEventListener('change', (e) => {
        sendMotorCommand('speed', parseFloat(e.target.value));
    });

    // Buttons
    elements.btnStart.addEventListener('click', () => {
        sendMotorCommand('speed', 50);  // Start at 50%
    });

    elements.btnStop.addEventListener('click', () => {
        sendMotorCommand('speed', 0);
    });

    elements.btnEmergency.addEventListener('click', () => {
        sendMotorCommand('emergency');
        addLog('critical', 'Emergency stop activated!');
    });

    elements.btnClearLog.addEventListener('click', clearLog);
}

// =============================================================================
// Initialization
// =============================================================================
function init() {
    console.log('[APP] Initializing dashboard...');

    initDegradationChart();
    setupEventListeners();

    // Update time every second
    setInterval(updateSystemTime, 1000);
    updateSystemTime();

    // Connect WebSocket
    connectWebSocket();

    console.log('[APP] Dashboard ready');
}

// Start when DOM is ready
document.addEventListener('DOMContentLoaded', init);
