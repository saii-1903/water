"""
dashboard.py -- CustomTkinter dashboard for Berry PPG hydration monitoring.

Provides a real-time GUI that:
  - Connects to a BerryMed pulse oximeter via BLE
  - Decodes Berry Protocol V1.5 packets
  - Displays live vitals (SpO2, HR, PI, battery)
  - Shows a rolling PPG waveform
  - Runs the hydration analysis pipeline and plots the trend
  - Supports simulation mode (--simulate) for testing without hardware

Usage:
    python dashboard.py              # Device mode
    python dashboard.py --simulate   # Simulation mode
"""

import sys
import os
import time
import queue
import threading
import argparse
from collections import deque

import numpy as np
import pandas as pd

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import config as cfg
from berry_protocol import BerryPacket, decode_packet
from ble_connector import (
    BerryBLEConnector, STATE_IDLE, STATE_SCANNING,
    STATE_CONNECTING, STATE_CONNECTED, STATE_DISCONNECTED, STATE_ERROR,
    BLEAK_AVAILABLE,
)
from signal_processing import preprocess
from feature_extraction import extract_features
from hydration_engine import analyse_hydration


# ─── Theme ───────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

C = cfg.COLORS  # shorthand


# =====================================================================
#  SIMULATION THREAD (for --simulate mode)
# =====================================================================

class SimulationThread(threading.Thread):
    """Generates fake BerryPackets from the PPG simulator."""

    def __init__(self, packet_queue: queue.Queue):
        super().__init__(daemon=True)
        self.packet_queue = packet_queue
        self._stop = threading.Event()

    def run(self):
        from ppg_simulator import generate_ppg

        sim = generate_ppg(duration_minutes=cfg.SIMULATION_DURATION_MINUTES, seed=42)
        ppg = sim["raw_ppg"]
        hydration = sim["hydration_factor"]
        fs = sim["fs"]
        n = len(ppg)

        idx = 0
        pkt_idx = 0
        interval = 1.0 / cfg.SIMULATION_SPEED_HZ

        while not self._stop.is_set() and idx < n:
            h = hydration[idx]

            # Simulate Berry packet fields from the synthetic signal
            pleth = int(np.clip((ppg[idx] / 2.5) * 100, 1, 100))
            hr = int(72 + (1.0 - h) * 16)
            spo2 = int(98 - (1.0 - h) * 3)
            pi_raw = int(np.clip(h * 150, 1, 200))

            pkt = BerryPacket(
                packet_index=pkt_idx % 256,
                status=0x08 if pleth > 0 else 0x00,
                spo2_avg=spo2, spo2_real=spo2,
                hr_avg=hr, hr_real=hr,
                rr_interval_raw=int(60000 / hr / 5) if hr > 0 else 0,
                pi_avg=pi_raw, pi_real=pi_raw,
                pleth_wave=pleth,
                adc_sample=int(ppg[idx] * 10000),
                battery=85,
                packet_freq=cfg.SIMULATION_SPEED_HZ,
            )

            try:
                self.packet_queue.put_nowait(pkt)
            except queue.Full:
                pass

            pkt_idx += 1
            idx += 1
            time.sleep(interval)

    def stop(self):
        self._stop.set()


# =====================================================================
#  VITAL CARD WIDGET
# =====================================================================

class VitalCard(ctk.CTkFrame):
    """A single vital-sign display card."""

    def __init__(self, parent, label: str, unit: str, **kwargs):
        super().__init__(parent, corner_radius=12, **kwargs)

        self.configure(fg_color=C["panel_bg"], border_color=C["grid"],
                       border_width=1)

        self._label = ctk.CTkLabel(self, text=label, font=("Segoe UI", 12),
                                   text_color=C["text"])
        self._label.pack(pady=(10, 0))

        self._value = ctk.CTkLabel(self, text="--", font=("Segoe UI Bold", 36),
                                   text_color=C["accent"])
        self._value.pack(pady=(2, 0))

        self._unit = ctk.CTkLabel(self, text=unit, font=("Segoe UI", 11),
                                  text_color="#8B949E")
        self._unit.pack(pady=(0, 10))

    def set_value(self, val: str, color: str | None = None):
        self._value.configure(text=val)
        if color:
            self._value.configure(text_color=color)


# =====================================================================
#  MAIN DASHBOARD
# =====================================================================

class HydrationDashboard(ctk.CTk):
    """Main application window."""

    def __init__(self, simulate: bool = False):
        super().__init__()

        self.title("PPG Hydration Trend Monitor")
        self.geometry(f"{cfg.DASHBOARD_WIDTH}x{cfg.DASHBOARD_HEIGHT}")
        self.configure(fg_color=C["background"])

        self._simulate = simulate
        self._ble = BerryBLEConnector()
        self._ble.state_callback = self._on_state_change

        # Data buffers
        self._pleth_buf = deque(maxlen=cfg.LIVE_WAVEFORM_MAX_POINTS)
        self._pi_history: list[float] = []
        self._hr_history: list[float] = []
        self._spo2_history: list[float] = []
        self._time_stamps: list[float] = []
        self._raw_pleth_for_analysis: list[float] = []
        self._analysis_results: list[dict] = []

        self._session_start: float | None = None
        self._total_packets = 0
        self._scan_results: list[tuple] = []
        self._sim_thread: SimulationThread | None = None
        self._analysis_running = False

        self._build_ui()
        self._create_graphs()
        self._poll_queue()

    # ─── UI Construction ─────────────────────────────────────────────

    def _build_ui(self):
        # ── Top Bar ──────────────────────────────────────────────────
        top = ctk.CTkFrame(self, fg_color=C["panel_bg"], corner_radius=0, height=60)
        top.pack(fill="x", padx=0, pady=0)
        top.pack_propagate(False)

        # Title
        ctk.CTkLabel(top, text="PPG Hydration Monitor",
                     font=("Segoe UI Bold", 16), text_color=C["accent"]
                     ).pack(side="left", padx=15)

        # Status LED
        self._status_dot = ctk.CTkLabel(top, text="\u2B24", font=("Segoe UI", 14),
                                        text_color="#8B949E")
        self._status_dot.pack(side="left", padx=(0, 5))

        self._status_label = ctk.CTkLabel(top, text="Idle", font=("Segoe UI", 12),
                                          text_color=C["text"])
        self._status_label.pack(side="left")

        # Right side controls
        if self._simulate:
            self._btn_connect = ctk.CTkButton(
                top, text="Start Simulation", width=140,
                command=self._toggle_simulation,
                fg_color=C["hydration_green"], hover_color="#2ea043",
            )
            self._btn_connect.pack(side="right", padx=10)
        else:
            # Device dropdown
            self._device_var = ctk.StringVar(value="Select device...")
            self._device_menu = ctk.CTkOptionMenu(
                top, variable=self._device_var, values=["Scan first..."],
                width=200, fg_color=C["panel_bg"],
            )
            self._device_menu.pack(side="right", padx=5)

            self._btn_connect = ctk.CTkButton(
                top, text="Connect", width=100,
                command=self._toggle_connect,
                fg_color=C["accent"],
            )
            self._btn_connect.pack(side="right", padx=5)

            self._btn_scan = ctk.CTkButton(
                top, text="Scan", width=80, command=self._start_scan,
                fg_color="#30363D", hover_color="#484F58",
            )
            self._btn_scan.pack(side="right", padx=5)

        # Mode label
        mode_text = "SIMULATION" if self._simulate else "DEVICE"
        ctk.CTkLabel(top, text=mode_text, font=("Segoe UI", 10),
                     text_color="#D29922",
                     corner_radius=4).pack(side="right", padx=10)

        # ── Main Content ─────────────────────────────────────────────
        content = ctk.CTkFrame(self, fg_color=C["background"])
        content.pack(fill="both", expand=True, padx=10, pady=10)

        # Left panel: vitals
        left = ctk.CTkFrame(content, fg_color=C["background"], width=200)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        self._card_spo2 = VitalCard(left, "SpO2", "%")
        self._card_spo2.pack(fill="x", pady=(0, 8))

        self._card_hr = VitalCard(left, "Heart Rate", "bpm")
        self._card_hr.pack(fill="x", pady=(0, 8))

        self._card_pi = VitalCard(left, "Perfusion Index", "%")
        self._card_pi.pack(fill="x", pady=(0, 8))

        self._card_battery = VitalCard(left, "Battery", "%")
        self._card_battery.pack(fill="x", pady=(0, 8))

        self._card_hydration = VitalCard(left, "Hydration", "Level")
        self._card_hydration.pack(fill="x", pady=(0, 8))

        # Center panel: graphs
        self._graph_frame = ctk.CTkFrame(content, fg_color=C["panel_bg"],
                                         corner_radius=12)
        self._graph_frame.pack(side="left", fill="both", expand=True)

        # ── Bottom Bar ───────────────────────────────────────────────
        bottom = ctk.CTkFrame(self, fg_color=C["panel_bg"], corner_radius=0,
                              height=40)
        bottom.pack(fill="x", padx=0, pady=0)
        bottom.pack_propagate(False)

        self._lbl_packets = ctk.CTkLabel(bottom, text="Packets: 0",
                                         font=("Segoe UI", 11),
                                         text_color="#8B949E")
        self._lbl_packets.pack(side="left", padx=15)

        self._lbl_timer = ctk.CTkLabel(bottom, text="Session: 00:00",
                                       font=("Segoe UI", 11),
                                       text_color="#8B949E")
        self._lbl_timer.pack(side="left", padx=15)

        self._lbl_trend = ctk.CTkLabel(bottom, text="Trend: --",
                                       font=("Segoe UI Bold", 11),
                                       text_color=C["accent"])
        self._lbl_trend.pack(side="right", padx=15)

        self._btn_export = ctk.CTkButton(
            bottom, text="Export CSV", width=100, height=28,
            command=self._export_csv,
            fg_color="#30363D", hover_color="#484F58",
        )
        self._btn_export.pack(side="right", padx=10)

    # ─── Graph Setup ─────────────────────────────────────────────────

    def _create_graphs(self):
        """Create embedded matplotlib figures for live data."""
        self._fig = Figure(figsize=(10, 6), dpi=100,
                           facecolor=C["background"])

        # Top: PPG Waveform
        self._ax_ppg = self._fig.add_subplot(2, 1, 1)
        self._ax_ppg.set_facecolor(C["panel_bg"])
        self._ax_ppg.set_title("Live PPG Waveform", color=C["text"],
                               fontsize=12, fontweight="bold")
        self._ax_ppg.set_ylabel("Pleth", color=C["text"])
        self._ax_ppg.tick_params(colors=C["text"], labelsize=8)
        self._ax_ppg.set_ylim(0, 105)
        self._ax_ppg.grid(True, color=C["grid"], alpha=0.5)
        for spine in self._ax_ppg.spines.values():
            spine.set_color(C["grid"])
        self._ppg_line, = self._ax_ppg.plot([], [], color=C["accent"],
                                             linewidth=1.5)

        # Bottom: Hydration Index Trend
        self._ax_hi = self._fig.add_subplot(2, 1, 2)
        self._ax_hi.set_facecolor(C["panel_bg"])
        self._ax_hi.set_title("Hydration Index Trend", color=C["text"],
                              fontsize=12, fontweight="bold")
        self._ax_hi.set_ylabel("HI (%)", color=C["text"])
        self._ax_hi.set_xlabel("Time (min)", color=C["text"])
        self._ax_hi.tick_params(colors=C["text"], labelsize=8)
        self._ax_hi.grid(True, color=C["grid"], alpha=0.5)
        self._ax_hi.axhline(0, color=C["text"], alpha=0.3, linestyle="--",
                            linewidth=0.8)
        for spine in self._ax_hi.spines.values():
            spine.set_color(C["grid"])
        self._hi_line, = self._ax_hi.plot([], [], color=C["hydration_green"],
                                           linewidth=2.0)

        # Add zone bands
        self._ax_hi.axhspan(0, 50, color=C["hydration_green"], alpha=0.06)
        self._ax_hi.axhspan(-10, 0, color=C["hydration_yellow"], alpha=0.06)
        self._ax_hi.axhspan(-25, -10, color=C["hydration_orange"], alpha=0.06)
        self._ax_hi.axhspan(-50, -25, color=C["hydration_red"], alpha=0.06)

        self._fig.tight_layout(pad=2.0)

        self._canvas = FigureCanvasTkAgg(self._fig, self._graph_frame)
        self._canvas.get_tk_widget().pack(fill="both", expand=True, padx=5,
                                          pady=5)

    # ─── BLE Callbacks ───────────────────────────────────────────────

    def _on_state_change(self, state: str):
        """Called from the BLE thread when connection state changes."""
        # Schedule UI update on main thread
        self.after(0, lambda: self._update_status(state))

    def _update_status(self, state: str):
        color_map = {
            STATE_IDLE: ("#8B949E", "Idle"),
            STATE_SCANNING: (C["accent"], "Scanning..."),
            STATE_CONNECTING: (C["hydration_yellow"], "Connecting..."),
            STATE_CONNECTED: (C["hydration_green"], "Connected"),
            STATE_DISCONNECTED: (C["hydration_orange"], "Disconnected"),
            STATE_ERROR: (C["hydration_red"], "Error"),
        }
        color, text = color_map.get(state, ("#8B949E", state))
        self._status_dot.configure(text_color=color)
        self._status_label.configure(text=text)

        if state == STATE_CONNECTED:
            self._btn_connect.configure(text="Disconnect",
                                        fg_color=C["hydration_red"])
            self._session_start = time.time()
        elif state in (STATE_DISCONNECTED, STATE_ERROR, STATE_IDLE):
            if not self._simulate:
                self._btn_connect.configure(text="Connect",
                                            fg_color=C["accent"])

    # ─── Scan / Connect ──────────────────────────────────────────────

    def _start_scan(self):
        self._ble.scan(duration=5.0, callback=self._on_scan_done)

    def _on_scan_done(self, devices: list):
        self._scan_results = devices
        if devices:
            names = [f"{name} ({addr})" for name, addr in devices]
            self.after(0, lambda: self._device_menu.configure(values=names))
            self.after(0, lambda: self._device_var.set(names[0]))
        else:
            self.after(0, lambda: self._device_var.set("No devices found"))

    def _toggle_connect(self):
        if self._ble.state == STATE_CONNECTED:
            self._ble.disconnect()
        else:
            sel = self._device_var.get()
            if "(" in sel and ")" in sel:
                addr = sel.split("(")[-1].rstrip(")")
                self._ble.connect(addr)

    def _toggle_simulation(self):
        if self._sim_thread and self._sim_thread.is_alive():
            self._sim_thread.stop()
            self._sim_thread = None
            self._btn_connect.configure(text="Start Simulation",
                                        fg_color=C["hydration_green"])
            self._update_status(STATE_DISCONNECTED)
        else:
            self._sim_thread = SimulationThread(self._ble.packet_queue)
            self._sim_thread.start()
            self._session_start = time.time()
            self._btn_connect.configure(text="Stop Simulation",
                                        fg_color=C["hydration_red"])
            self._update_status(STATE_CONNECTED)

    # ─── Data Processing Loop ────────────────────────────────────────

    def _poll_queue(self):
        """Poll the packet queue and update UI (runs every DASHBOARD_POLL_MS)."""
        batch_limit = 20  # Process at most 20 packets per poll
        processed = 0

        while processed < batch_limit:
            try:
                pkt: BerryPacket = self._ble.packet_queue.get_nowait()
            except queue.Empty:
                break

            self._total_packets += 1
            processed += 1

            # Update vitals
            if pkt.spo2_valid:
                self._card_spo2.set_value(
                    str(pkt.spo2_avg),
                    C["hydration_green"] if pkt.spo2_avg >= 95
                    else C["hydration_yellow"] if pkt.spo2_avg >= 90
                    else C["hydration_red"]
                )
                self._spo2_history.append(pkt.spo2_avg)

            if pkt.hr_valid:
                self._card_hr.set_value(
                    str(pkt.hr_avg),
                    C["accent"] if 60 <= pkt.hr_avg <= 100
                    else C["hydration_yellow"]
                )
                self._hr_history.append(pkt.hr_avg)

            if pkt.pi_valid:
                self._card_pi.set_value(
                    f"{pkt.pi_percent:.1f}",
                    C["hydration_green"] if pkt.pi_percent > 5.0
                    else C["hydration_yellow"] if pkt.pi_percent > 1.0
                    else C["hydration_red"]
                )
                self._pi_history.append(pkt.pi_percent)

            self._card_battery.set_value(
                str(pkt.battery),
                C["hydration_green"] if pkt.battery > 30
                else C["hydration_yellow"] if pkt.battery > 10
                else C["hydration_red"]
            )

            # PPG waveform buffer
            if pkt.pleth_wave > 0:
                self._pleth_buf.append(pkt.pleth_wave)
                self._raw_pleth_for_analysis.append(pkt.pleth_wave)

            # Timestamp
            if self._session_start:
                elapsed = time.time() - self._session_start
                self._time_stamps.append(elapsed)

        # Update graphs periodically (every 5th poll to save CPU)
        if self._total_packets % 10 == 0 and len(self._pleth_buf) > 2:
            self._update_ppg_graph()

        # Run hydration analysis every 30 seconds of data
        analysis_rate = cfg.SIMULATION_SPEED_HZ if self._simulate else 50
        window_samples = cfg.FEATURE_WINDOW_SECONDS * analysis_rate
        if len(self._raw_pleth_for_analysis) >= window_samples and not self._analysis_running:
            self._run_analysis()

        # Update footer
        self._lbl_packets.configure(text=f"Packets: {self._total_packets:,}")
        if self._session_start:
            elapsed = time.time() - self._session_start
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            self._lbl_timer.configure(text=f"Session: {mins:02d}:{secs:02d}")

        # Schedule next poll
        self.after(cfg.DASHBOARD_POLL_MS, self._poll_queue)

    # ─── Graph Updates ───────────────────────────────────────────────

    def _update_ppg_graph(self):
        """Update the live PPG waveform graph."""
        data = list(self._pleth_buf)
        x = list(range(len(data)))
        self._ppg_line.set_data(x, data)
        self._ax_ppg.set_xlim(0, max(len(data), 10))
        self._canvas.draw_idle()

    def _update_hi_graph(self, hi_times: list, hi_values: list,
                         hi_colors: list):
        """Update the hydration index trend graph."""
        self._hi_line.set_data(hi_times, hi_values)
        if hi_values:
            self._ax_hi.set_xlim(0, max(hi_times) + 0.5)
            vmin = min(hi_values) - 5
            vmax = max(hi_values) + 5
            self._ax_hi.set_ylim(min(vmin, -15), max(vmax, 10))

            # Update line color based on latest value
            last_val = hi_values[-1]
            if last_val >= 0:
                self._hi_line.set_color(C["hydration_green"])
            elif last_val >= -10:
                self._hi_line.set_color(C["hydration_yellow"])
            elif last_val >= -25:
                self._hi_line.set_color(C["hydration_orange"])
            else:
                self._hi_line.set_color(C["hydration_red"])

        self._canvas.draw_idle()

    # ─── Hydration Analysis ──────────────────────────────────────────

    def _run_analysis(self):
        """Run the hydration pipeline on accumulated data."""
        self._analysis_running = True

        def _worker():
            try:
                raw = np.array(self._raw_pleth_for_analysis, dtype=float)

                # Normalize pleth (0-100) to ~0-2 volt-like range
                raw_norm = raw / 50.0

                fs = cfg.SIMULATION_SPEED_HZ if self._simulate else cfg.BERRY_DEFAULT_RATE_HZ
                proc = preprocess(raw_norm, fs)

                if len(proc["peaks"]) < cfg.MIN_PEAKS_PER_WINDOW:
                    self._analysis_running = False
                    return

                features = extract_features(
                    corrected=proc["corrected"],
                    raw_ppg=raw_norm,
                    peaks=proc["peaks"],
                    valleys=proc["valleys"],
                    sqi=proc["sqi"],
                    fs=fs,
                )

                if features.empty:
                    self._analysis_running = False
                    return

                hydration = analyse_hydration(features)
                results = hydration["results"]

                hi_times = (results["window_center_s"] / 60).tolist()
                hi_values = results["hi_smoothed"].tolist()
                hi_colors = results["zone_color"].tolist()
                last_level = results["hydration_level"].iloc[-1]
                last_hi = results["hi_smoothed"].iloc[-1]
                trend = hydration["overall_kendall"]["trend"]

                # Schedule UI updates on main thread
                self.after(0, lambda: self._update_hi_graph(
                    hi_times, hi_values, hi_colors))
                self.after(0, lambda: self._card_hydration.set_value(
                    last_level.split()[0],  # First word
                    C["hydration_green"] if last_hi >= 0
                    else C["hydration_yellow"] if last_hi >= -10
                    else C["hydration_orange"] if last_hi >= -25
                    else C["hydration_red"]
                ))
                self.after(0, lambda: self._lbl_trend.configure(
                    text=f"Trend: {trend}",
                    text_color=C["hydration_green"] if "Increasing" in trend
                    else C["hydration_red"] if "Decreasing" in trend
                    else C["text"]
                ))

            except Exception as e:
                print(f"Analysis error: {e}")
            finally:
                self._analysis_running = False

        threading.Thread(target=_worker, daemon=True).start()

    # ─── Export ──────────────────────────────────────────────────────

    def _export_csv(self):
        """Export collected data to CSV."""
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # Export vitals history
        n = min(len(self._time_stamps),
                len(self._hr_history),
                len(self._pi_history))
        if n > 0:
            df = pd.DataFrame({
                "time_s": self._time_stamps[:n],
                "hr_bpm": self._hr_history[:n],
                "pi_percent": self._pi_history[:n],
            })
            path = os.path.join(cfg.OUTPUT_DIR, f"vitals_{timestamp}.csv")
            df.to_csv(path, index=False)

        # Export raw pleth
        if self._raw_pleth_for_analysis:
            pleth_df = pd.DataFrame({"pleth": self._raw_pleth_for_analysis})
            ppath = os.path.join(cfg.OUTPUT_DIR, f"pleth_{timestamp}.csv")
            pleth_df.to_csv(ppath, index=False)

        self._lbl_trend.configure(
            text=f"Exported to output/", text_color=C["hydration_green"]
        )


# =====================================================================
#  MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PPG Hydration Trend Monitor Dashboard"
    )
    parser.add_argument("--simulate", action="store_true",
                        help="Run in simulation mode without a real device")
    args = parser.parse_args()

    if not args.simulate and not BLEAK_AVAILABLE:
        print("Warning: 'bleak' not installed. Running in simulation mode.")
        print("Install with: pip install bleak")
        args.simulate = True

    app = HydrationDashboard(simulate=args.simulate)
    app.mainloop()


if __name__ == "__main__":
    main()
