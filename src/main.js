
import './style.css';
import { AudioCapture } from './audio/audioCapture.js';

const app = document.querySelector('#app');

app.innerHTML = `
  <div class="app-layout">

    <!-- Sidebar -->
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-icon">)))</div>
        <div>
          <h2>Sonic<span>Pulse</span></h2>
          <p>Sound awareness</p>
        </div>
      </div>

      <div class="sidebar-label">WORKSPACE</div>

      <nav class="navigation">
        <a class="nav-item active" href="#overview">
          <span>◫</span> Overview
        </a>

        <div class="nav-item disabled">
          <span>◉</span> Sound monitor
          <small>Coming soon</small>
        </div>

        <div class="nav-item disabled">
          <span>♫</span> Sound profiles
          <small>Coming soon</small>
        </div>

        <div class="nav-item disabled">
          <span>◷</span> Sound history
          <small>Coming soon</small>
        </div>
      </nav>

      <div class="sidebar-label settings-label">PREFERENCES</div>

      <div class="nav-item disabled">
        <span>⚙</span> Settings
        <small>Coming soon</small>
      </div>

      <div class="sidebar-bottom">
        <div class="privacy-icon">◇</div>
        <div>
          <strong>Privacy first</strong>
          <p>Audio processing runs locally in your browser.</p>
        </div>
      </div>
    </aside>

    <!-- Main content -->
    <main class="main-content" id="overview">

      <header class="topbar">
        <div>
          <span class="breadcrumb">Workspace / Overview</span>
        </div>

        <div class="topbar-right">
          <span class="offline-indicator">
            <span class="status-dot"></span>
            AI engine not connected
          </span>
          <div class="avatar">S</div>
        </div>
      </header>

      <section class="page-content">

        <div class="welcome-section">
          <div>
            <p class="eyebrow">YOUR ENVIRONMENT, MADE ACCESSIBLE</p>
            <h1>Good to see you.</h1>
            <p class="subtitle">
              Stay aware of the sounds happening around you.
            </p>
          </div>

          <div class="date-label" id="today-date"></div>
        </div>

        <!-- Statistics -->
        <section class="stats-grid">

          <article class="stat-card">
            <div class="stat-top">
              <span>Monitoring status</span>
              <span class="stat-icon blue">◉</span>
            </div>
            <h2 id="monitoring-value">Inactive</h2>
            <p id="monitoring-description">Microphone not connected</p>
          </article>

          <article class="stat-card">
            <div class="stat-top">
              <span>Events detected today</span>
              <span class="stat-icon purple">♫</span>
            </div>
            <h2>0</h2>
            <p>No events recorded</p>
          </article>

          <article class="stat-card">
            <div class="stat-top">
              <span>Personal sounds</span>
              <span class="stat-icon green">◎</span>
            </div>
            <h2>0</h2>
            <p>No custom sounds enrolled</p>
          </article>

          <article class="stat-card">
            <div class="stat-top">
              <span>Last alert</span>
              <span class="stat-icon orange">♧</span>
            </div>
            <h2>—</h2>
            <p>Nothing to display yet</p>
          </article>

        </section>

        <!-- Monitoring panel -->
        <section class="monitor-card">

          <div class="section-heading">
            <div>
              <span class="eyebrow">REAL-TIME AUDIO</span>
              <h2>Sound monitor</h2>
              <p>Listen to and understand your surroundings.</p>
            </div>

            <span class="monitor-status" id="monitor-status"
              aria-live="polite">
              <span class="status-dot"></span>
              <span id="monitor-status-label">Not listening</span>
            </span>
          </div>

          <div class="monitor-visual">

            <div class="sound-circle">
              <div class="sound-circle-inner">
                <span>♫</span>
              </div>
            </div>

            <h3 id="monitor-heading">Ready to listen?</h3>

            <p id="monitor-description">
              Start monitoring when you are ready.
              Your browser will ask for microphone permission.
            </p>

            <button class="start-button" id="monitor-button" type="button">
              <span id="monitor-button-icon">◉</span>
              <span id="monitor-button-label">Start monitoring</span>
            </button>

            <p class="monitor-message" id="monitor-message"
              role="status" aria-live="polite"></p>

            <div class="privacy-note" id="privacy-note">
              ◈ Your microphone has not been accessed.
            </div>

          </div>
        </section>

        <!-- Lower dashboard -->
        <section class="bottom-grid">

          <article class="panel">
            <div class="panel-heading">
              <div>
                <h2>Important sounds</h2>
                <p>Events we plan to recognize</p>
              </div>
              <span class="small-tag">Planned</span>
            </div>

            <div class="sound-list">

              <div class="sound-item">
                <div class="event-icon danger">♧</div>
                <div class="event-details">
                  <strong>Alarm</strong>
                  <span>Smoke alarms and sirens</span>
                </div>
                <span class="priority high">High</span>
              </div>

              <div class="sound-item">
                <div class="event-icon blue">♬</div>
                <div class="event-details">
                  <strong>Doorbell</strong>
                  <span>Doorbell and knocking</span>
                </div>
                <span class="priority medium">Medium</span>
              </div>

              <div class="sound-item">
                <div class="event-icon purple">♫</div>
                <div class="event-details">
                  <strong>Phone</strong>
                  <span>Phone and notification sounds</span>
                </div>
                <span class="priority medium">Medium</span>
              </div>

              <div class="sound-item">
                <div class="event-icon green">♧</div>
                <div class="event-details">
                  <strong>Household</strong>
                  <span>Appliance and daily sounds</span>
                </div>
                <span class="priority low">Normal</span>
              </div>

            </div>
          </article>

          <article class="panel">
            <div class="panel-heading">
              <div>
                <h2>Recent activity</h2>
                <p>Your latest detected events</p>
              </div>
            </div>

            <div class="empty-state">
              <div class="empty-icon">◷</div>
              <h3>No activity yet</h3>
              <p>
                Detected sounds will appear here
                after the AI engine is connected.
              </p>
            </div>
          </article>

        </section>

        <footer class="footer">
          <span>SonicPulse · Environmental Sound Awareness</span>
          <span>Built with privacy in mind</span>
        </footer>

      </section>
    </main>
  </div>
`;

// --------------------------------------------------
// Date
// --------------------------------------------------

const dateElement = document.querySelector('#today-date');

if (dateElement) {
  dateElement.textContent = new Date().toLocaleDateString(
    'en-IN',
    {
      weekday: 'long',
      day: 'numeric',
      month: 'long',
      year: 'numeric'
    }
  );
}

// --------------------------------------------------
// Microphone monitoring
// --------------------------------------------------

const monitorButton = document.querySelector('#monitor-button');
const monitorButtonIcon = document.querySelector('#monitor-button-icon');
const monitorButtonLabel = document.querySelector('#monitor-button-label');

const monitorStatus = document.querySelector('#monitor-status');
const monitorStatusLabel = document.querySelector('#monitor-status-label');

const monitoringValue = document.querySelector('#monitoring-value');
const monitoringDescription = document.querySelector(
  '#monitoring-description'
);

const monitorHeading = document.querySelector('#monitor-heading');
const monitorDescription = document.querySelector('#monitor-description');

const monitorMessage = document.querySelector('#monitor-message');
const privacyNote = document.querySelector('#privacy-note');

let microphoneWasStarted = false;

// Create the audio capture service.
const audioCapture = new AudioCapture({
  onStateChange: ({ state, message }) => {
    updateMonitoringUI(state, message);
  }
});

// Update the dashboard whenever microphone state changes.
function updateMonitoringUI(state, message = '') {
  const isActive = state === 'active';

  const isPending =
    state === 'requesting' || state === 'stopping';

  const statusLabels = {
    idle: 'Not listening',
    requesting: 'Requesting permission',
    active: 'Listening',
    stopping: 'Stopping',
    error: 'Not listening'
  };

  monitorStatusLabel.textContent =
    statusLabels[state] || 'Not listening';

  monitorStatus.classList.toggle('is-active', isActive);

  monitoringValue.textContent =
    isActive ? 'Active' :
    isPending ? 'Connecting' : 'Inactive';

  monitoringDescription.textContent =
    isActive
      ? 'Microphone connected'
      : isPending
        ? 'Connecting to microphone...'
        : 'Microphone not connected';

  monitorHeading.textContent =
    isActive
      ? 'SonicPulse is listening'
      : isPending
        ? 'Connecting to microphone...'
        : state === 'error'
          ? 'Microphone unavailable'
          : 'Ready to listen?';

  monitorDescription.textContent =
    isActive
      ? 'Microphone audio is being captured locally in this browser.'
      : isPending
        ? 'Please wait while SonicPulse connects to your microphone.'
        : 'Start monitoring when you are ready. Your browser will ask for microphone permission.';

  monitorButton.disabled = isPending;

  monitorButtonLabel.textContent =
    isActive
      ? 'Stop monitoring'
      : state === 'requesting'
        ? 'Requesting access...'
        : state === 'stopping'
          ? 'Stopping...'
          : 'Start monitoring';

  monitorButtonIcon.textContent = isActive ? '■' : '◉';

  monitorButton.classList.toggle('is-active', isActive);

  privacyNote.textContent =
    isActive
      ? '◈ Microphone active. Audio stays in this browser and is not uploaded.'
      : microphoneWasStarted
        ? '◈ Microphone disconnected. No audio is being captured.'
        : '◈ Your microphone has not been accessed.';

  if (state === 'error') {
    monitorMessage.textContent = message || 'Unable to access the microphone.';
  } else if (state === 'requesting' || state === 'idle') {
    monitorMessage.textContent = '';
  }
}

// Start or stop microphone capture when the button is clicked.
monitorButton.addEventListener('click', async () => {
  monitorMessage.textContent = '';

  if (audioCapture.isActive) {
    try {
      await audioCapture.stop();
    } catch (error) {
      monitorMessage.textContent =
        error.message || 'Unable to stop microphone capture.';
    }

    return;
  }

  try {
    const audioNodes = await audioCapture.start();

    microphoneWasStarted = true;

    monitoringDescription.textContent =
      `Microphone connected · ${audioNodes.sampleRate.toLocaleString()} Hz`;

    privacyNote.textContent =
      '◈ Microphone active. Audio stays in this browser and is not uploaded.';
  } catch (error) {
    monitorMessage.textContent =
      error.message || 'Unable to start microphone capture.';
  }
});

// Initial dashboard state.
updateMonitoringUI('idle');
