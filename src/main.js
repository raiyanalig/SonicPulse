
import './style.css';

const app = document.querySelector('#app');

app.innerHTML = `
  <div class="app-layout">

    <!-- Sidebar -->
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-icon">◖)))</div>
        <div>
          <h2>SonicPulse <span> AI</span></h2>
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
          <p>Audio processing will run locally in your browser.</p>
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
            <h2>Inactive</h2>
            <p>Microphone not connected</p>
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

            <span class="monitor-status">
              <span class="status-dot"></span>
              Not listening
            </span>
          </div>

          <div class="monitor-visual">

            <div class="sound-circle">
              <div class="sound-circle-inner">
                <span>♫</span>
              </div>
            </div>

            <h3>Ready to listen?</h3>

            <p>
              Your microphone is currently inactive.
              Audio monitoring will be enabled in Module 2.
            </p>

            <button class="start-button" disabled
              title="Microphone functionality will be added in Module 2">
              <span>◉</span>
              Microphone setup — coming next
            </button>

            <div class="privacy-note">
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
                after audio monitoring is enabled.
              </p>
            </div>
          </article>

        </section>

        <footer class="footer">
          <span>SonicPulse AI · Environmental Sound Awareness</span>
          <span>Built with privacy in mind</span>
        </footer>

      </section>
    </main>
  </div>
`;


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
