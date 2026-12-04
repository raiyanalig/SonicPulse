
import './style.css';
import { SoundRecognitionEngine } from './ml/soundRecognitionEngine.js';
import { AudioSession } from './audio/audioSession.js';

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


// --------------------------------------------------
// Microphone monitoring and audio pipeline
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

// Recent activity container.
const recentActivityContainer =
  document.querySelector('.empty-state');

// Update the AI status in the top navigation.
const aiEngineIndicator =
  document.querySelector('.offline-indicator');

function updateAiEngineStatus(state) {
  if (!aiEngineIndicator) return;

  const labels = {
    loading: 'Loading YAMNet model',
    ready: 'YAMNet AI ready',
    error: 'AI engine unavailable',
    closed: 'AI engine disconnected'
  };

  const dot = document.createElement('span');
  dot.className = 'status-dot';

  aiEngineIndicator.replaceChildren(
    dot,
    document.createTextNode(labels[state] || 'AI engine not connected')
  );

  aiEngineIndicator.classList.toggle(
    'is-active',
    state === 'ready'
  );
}

// Display live model predictions in Recent Activity.

function renderRecognitionResult(result) {
  if (!recentActivityContainer) return;

  const predictions = (result.predictions || []).slice(0, 3);
  const confirmed = result.confirmedSounds || [];

  const heading = document.createElement('h3');
  heading.textContent = 'Live sound recognition';

  const description = document.createElement('p');
  description.textContent =
    'Environmental sounds analyzed by the YAMNet neural network.';

  const predictionHeading = document.createElement('h4');
  predictionHeading.textContent = 'Model predictions';

  const predictionList = document.createElement('div');
  predictionList.className = 'sound-list';

  if (predictions.length === 0) {
    const empty = document.createElement('p');
    empty.textContent = 'No predictions available yet.';
    predictionList.append(empty);
  }

  predictions.forEach((prediction) => {
    const row = document.createElement('div');
    row.className = 'sound-item';

    const details = document.createElement('div');
    details.className = 'event-details';

    const name = document.createElement('strong');
    name.textContent = prediction.name;

    const score = document.createElement('span');
    score.textContent = 'Raw model prediction';

    const percentage = document.createElement('span');
    percentage.className = 'priority medium';
    percentage.textContent =
      `${(prediction.score * 100).toFixed(1)}%`;

    details.append(name, score);
    row.append(details, percentage);
    predictionList.append(row);
  });

  const confirmedHeading = document.createElement('h4');
  confirmedHeading.textContent = 'Persistent sound patterns';

  const confirmedList = document.createElement('div');
  confirmedList.className = 'sound-list';

  if (confirmed.length === 0) {
    const pending = document.createElement('p');

    pending.textContent =
      'No persistent sound pattern confirmed yet.';

    confirmedList.append(pending);
  }

  confirmed.forEach((sound) => {
    const row = document.createElement('div');
    row.className = 'sound-item';

    const details = document.createElement('div');
    details.className = 'event-details';

    const name = document.createElement('strong');
    name.textContent = sound.name;

    const information = document.createElement('span');
    information.textContent =
      `${sound.occurrences} matching frames`;

    const percentage = document.createElement('span');
    percentage.className = 'priority high';
    percentage.textContent =
      `${(sound.weightedScore * 100).toFixed(1)}%`;

    details.append(name, information);
    row.append(details, percentage);
    confirmedList.append(row);
  });

  recentActivityContainer.replaceChildren(
    heading,
    description,
    predictionHeading,
    predictionList,
    confirmedHeading,
    confirmedList
  );
}


// Create the YAMNet recognition engine.
const recognitionEngine = new SoundRecognitionEngine({
  maxResults: 5,
  scoreThreshold: 0,

  onStateChange: ({ state }) => {
    updateAiEngineStatus(state);
  },

  onResult: (result) => {
    renderRecognitionResult(result);
  },

  onError: (error) => {
    console.error('[SonicPulse AI Error]', error);
  }
});


// Create the complete audio processing session.
const audioSession = new AudioSession({

  // Handle microphone and audio pipeline states.
  onStateChange: ({ state, message }) => {
    if (state === 'active') {
      microphoneWasStarted = true;

      // The microphone is connected, but the audio
      // processing worklet is still initializing.
      updateMonitoringUI('connecting');
      return;
    }

    if (state === 'streaming') {
      updateMonitoringUI('active');
      return;
    }

    updateMonitoringUI(state, message);
  },

  // Receive prepared audio frames.
  onAudioFrame: (frame) => {
  recognitionEngine.recognize(frame);
},

  // Receive relative microphone sound levels.
  onAudioLevel: ({ soundLevel, peakLevel }) => {
    monitorStatus.setAttribute(
      'aria-label',
      `Listening. Relative sound level ${soundLevel} out of 100. Peak ${peakLevel} out of 100.`
    );
  },

  // Handle audio processing errors.
  onError: (error) => {
    console.error('[SonicPulse Audio Error]', error);

    monitorMessage.textContent =
      error?.message || 'An audio processing error occurred.';
  }
});

// --------------------------------------------------
// Update dashboard based on monitoring state
// --------------------------------------------------

function updateMonitoringUI(state, message = '') {

  const isActive = state === 'active';

  const isPending = [
    'requesting',
    'connecting',
    'stopping'
  ].includes(state);

  const statusLabels = {
    idle: 'Not listening',
    requesting: 'Requesting permission',
    connecting: 'Connecting audio pipeline',
    active: 'Listening',
    stopping: 'Stopping',
    error: 'Not listening'
  };

  monitorStatusLabel.textContent =
    statusLabels[state] || 'Not listening';

  monitorStatus.classList.toggle('is-active', isActive);

  monitoringValue.textContent =
    isActive
      ? 'Active'
      : isPending
        ? 'Connecting'
        : 'Inactive';

  monitoringDescription.textContent =
    isActive
      ? 'Microphone and audio pipeline connected'
      : isPending
        ? 'Connecting to microphone...'
        : 'Microphone not connected';

  monitorHeading.textContent =
    isActive
      ? 'SonicPulse is listening'
      : isPending
        ? 'Connecting to audio...'
        : state === 'error'
          ? 'Microphone unavailable'
          : 'Ready to listen?';

  monitorDescription.textContent =
    isActive
      ? 'Audio is being captured and prepared locally for AI processing.'
      : isPending
        ? 'Please wait while SonicPulse initializes the audio pipeline.'
        : state === 'error'
          ? 'Check your microphone permission and browser compatibility.'
          : 'Start monitoring when you are ready. Your browser will ask for microphone permission.';

  monitorButton.disabled = isPending;

  monitorButtonLabel.textContent =
    isActive
      ? 'Stop monitoring'
      : state === 'requesting'
        ? 'Requesting access...'
        : state === 'stopping'
          ? 'Stopping...'
          : state === 'connecting'
            ? 'Connecting...'
            : 'Start monitoring';

  monitorButtonIcon.textContent =
    isActive ? '■' : '◉';

  monitorButton.classList.toggle('is-active', isActive);

  privacyNote.textContent =
    isActive
      ? '◈ Audio is processed locally. Nothing is being uploaded.'
      : microphoneWasStarted
        ? '◈ Microphone disconnected. No audio is being captured.'
        : '◈ Your microphone has not been accessed.';

  if (state === 'error') {
    monitorMessage.textContent =
      message || 'Unable to start audio monitoring.';
  } else if (
    state === 'requesting' ||
    state === 'connecting' ||
    state === 'idle'
  ) {
    monitorMessage.textContent = '';
  }
}

// --------------------------------------------------
// Start and stop monitoring
// --------------------------------------------------


monitorButton.addEventListener('click', async () => {

  monitorMessage.textContent = '';

  // Stop the current session.
  if (audioSession.isRunning) {
    try {
      await audioSession.stop();
      recognitionEngine.resetHistory();
    } catch (error) {
      monitorMessage.textContent =
        error.message || 'Unable to stop monitoring.';
    }

    return;
  }

  // Show model-loading status.
  monitorButton.disabled = true;

  monitorButtonLabel.textContent = 'Loading AI model...';

  monitorHeading.textContent =
    'Preparing sound recognition...';

  monitorStatusLabel.textContent = 'Loading AI model';

  monitorMessage.textContent =
    'Loading the YAMNet model. An internet connection is required on first load.';

  try {
    // Step 1: Load the pretrained neural network.
    await recognitionEngine.load();

    monitorMessage.textContent =
      'YAMNet loaded. Connecting microphone...';

    // Step 2: Start microphone and audio processing.
    recognitionEngine.resetHistory();
    const sessionInfo = await audioSession.start();

    microphoneWasStarted = true;

    console.info(
      '[SonicPulse] Recognition started:',
      sessionInfo
    );

    monitoringDescription.textContent =
      `Microphone connected · ${sessionInfo.sampleRate.toLocaleString()} Hz`;

  } catch (error) {

    console.error(
      '[SonicPulse] Recognition startup failed:',
      error
    );

    updateMonitoringUI('error', error.message);

    monitorMessage.textContent =
      error.message || 'Unable to start sound recognition.';

  } finally {

    if (!audioSession.isRunning) {
      monitorButton.disabled = false;
    }
  }
});


// Set the initial dashboard state.
updateMonitoringUI('idle');
