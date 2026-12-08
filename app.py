<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Urban Air Quality Dashboard</title>
    <!-- Tailwind CSS -->
    <script src="https://cdn.tailwindcss.com"></script>
    <!-- Leaflet CSS & JS for OpenStreetMap interactive visualization -->
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
    <!-- Google Fonts: Inter -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">

    <style>
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #f3f7f4;
            color: #174c35;
            margin: 0;
            padding: 0;
        }

        /* Streamlit Sidebar Styling */
        .st-sidebar {
            background-color: #e5efe8;
            transition: transform 0.3s ease-in-out;
        }

        /* Custom Metric Card matching Streamlit CSS */
        .metric-card {
            background-color: white;
            padding: 22px 18px;
            border-radius: 14px;
            border-left: 5px solid #269b65;
            box-shadow: 0px 3px 12px rgba(0, 0, 0, 0.06);
            min-height: 125px;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0px 6px 16px rgba(0, 0, 0, 0.08);
        }

        .metric-label {
            color: #60766a;
            font-size: 14px;
            font-weight: 600;
        }

        .metric-value {
            color: #174c35;
            font-size: 28px;
            font-weight: 700;
            margin-top: 8px;
            margin-bottom: 4px;
            line-height: 1.2;
        }

        .main-title {
            font-size: 34px;
            font-weight: 700;
            color: #174c35;
            margin-bottom: 5px;
            line-height: 1.2;
        }

        .subtitle {
            color: #61756a;
            font-size: 15px;
            margin-bottom: 20px;
        }

        .section-heading {
            color: #174c35;
            font-size: 21px;
            font-weight: 700;
            margin-bottom: 12px;
        }

        .footer {
            text-align: center;
            color: #718078;
            font-size: 13px;
            padding: 25px 0px;
        }

        /* Streamlit Range Slider Styling */
        input[type=range] {
            -webkit-appearance: none;
            width: 100%;
            background: transparent;
        }

        input[type=range]::-webkit-slider-runnable-track {
            width: 100%;
            height: 6px;
            cursor: pointer;
            background: #c5d9cc;
            border-radius: 4px;
        }

        input[type=range]::-webkit-slider-thumb {
            height: 16px;
            width: 16px;
            border-radius: 50%;
            background: #ff4b4b;
            cursor: pointer;
            -webkit-appearance: none;
            margin-top: -5px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.3);
        }

        /* Streamlit Form Container */
        .st-form {
            border: 1px solid rgba(23, 76, 53, 0.18);
            border-radius: 10px;
            padding: 16px;
            background-color: rgba(255, 255, 255, 0.35);
        }

        /* Custom Leaflet Map Legend */
        .map-legend {
            background: rgba(255, 255, 255, 0.85);
            backdrop-filter: blur(2px);
            padding: 8px 12px;
            border-radius: 8px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.12);
            font-size: 12px;
            color: #262730;
            display: flex;
            align-items: center;
            gap: 14px;
        }

        /* Table styling matching st.dataframe */
        .st-dataframe-container {
            background: white;
            border-radius: 10px;
            border: 1px solid #e0e8e3;
            overflow: hidden;
            box-shadow: 0 1px 4px rgba(0,0,0,0.03);
        }

        .st-dataframe th {
            background-color: #f8faf9;
            color: #60766a;
            font-weight: 600;
            font-size: 13px;
            text-align: right;
            padding: 10px 14px;
            border-bottom: 1px solid #e6ece8;
        }

        .st-dataframe td {
            padding: 9px 14px;
            font-size: 13.5px;
            color: #1f2937;
            text-align: right;
            border-bottom: 1px solid #f0f4f1;
            font-variant-numeric: tabular-nums;
        }

        .st-dataframe tr:last-child td {
            border-bottom: none;
        }

        .st-dataframe tr:hover td {
            background-color: #f4f9f6;
        }
    </style>
</head>
<body class="min-h-screen flex flex-col lg:flex-row">

    <!-- Mobile Header Bar -->
    <div class="lg:hidden flex items-center justify-between bg-[#e5efe8] px-4 py-3 border-b border-[#d0e0d5] sticky top-0 z-30">
        <div class="flex items-center gap-2 font-bold text-[#174c35]">
            <span>🌍</span>
            <span>Urban Air Quality</span>
        </div>
        <button id="mobile-menu-btn" class="p-2 rounded-lg bg-white/70 text-[#174c35] hover:bg-white focus:outline-none">
            <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 6h16M4 12h16M4 18h16"></path>
            </svg>
        </button>
    </div>

    <!-- Sidebar Backdrop for Mobile -->
    <div id="sidebar-backdrop" class="fixed inset-0 bg-black/30 z-30 hidden lg:hidden"></div>

    <!-- 6. SIDEBAR USER CONTROLS -->
    <aside id="sidebar" class="st-sidebar fixed lg:sticky top-0 left-0 h-screen w-80 shrink-0 p-6 overflow-y-auto z-40 transform -translate-x-full lg:translate-x-0 border-r border-[#d4e3d9] flex flex-col justify-between">
        <div>
            <!-- Close button on mobile -->
            <div class="flex items-center justify-between mb-4">
                <h2 class="text-xl font-bold text-[#174c35] flex items-center gap-2">
                    <span>⚙️</span> Dashboard Controls
                </h2>
                <button id="close-sidebar-btn" class="lg:hidden text-[#61756a] hover:text-[#174c35] p-1">
                    ✕
                </button>
            </div>

            <h3 class="text-base font-semibold text-[#174c35] mb-3">Select Analysis Parameters</h3>

            <!-- st.sidebar.form("analysis_form") -->
            <form id="analysis-form" class="st-form space-y-5">
                <!-- Select Monitoring Station -->
                <div>
                    <label for="station-select" class="block text-sm font-medium text-[#174c35] mb-1.5">
                        Select Monitoring Station
                    </label>
                    <select id="station-select" class="w-full bg-white border border-[#c8d8ce] rounded-lg px-3 py-2 text-sm text-[#1f2937] focus:outline-none focus:ring-2 focus:ring-[#269b65] focus:border-transparent">
                        <option value="Shivajinagar" selected>Shivajinagar</option>
                        <option value="Hadapsar">Hadapsar</option>
                        <option value="Katraj">Katraj</option>
                        <option value="Kothrud">Kothrud</option>
                        <option value="Bhosari">Bhosari</option>
                        <option value="Pimpri">Pimpri</option>
                    </select>
                </div>

                <!-- Choose Analysis Date -->
                <div>
                    <label for="date-input" class="block text-sm font-medium text-[#174c35] mb-1.5">
                        Choose Analysis Date
                    </label>
                    <input type="date" id="date-input" value="2026-12-07" class="w-full bg-white border border-[#c8d8ce] rounded-lg px-3 py-2 text-sm text-[#1f2937] focus:outline-none focus:ring-2 focus:ring-[#269b65] focus:border-transparent">
                </div>

                <!-- Back-Trajectory Duration (Hours) -->
                <div>
                    <div class="flex justify-between items-center mb-1">
                        <label for="duration-slider" class="text-sm font-medium text-[#174c35]">
                            Back-Trajectory Duration (Hours)
                        </label>
                        <span id="slider-val-display" class="text-xs font-bold text-[#ff4b4b] bg-white px-2 py-0.5 rounded border border-[#e0e8e3]">
                            6
                        </span>
                    </div>
                    <input type="range" id="duration-slider" min="1" max="12" value="6" class="my-1">
                    <div class="flex justify-between text-[11px] text-[#61756a] mt-0.5">
                        <span>1</span>
                        <span>12</span>
                    </div>
                </div>

                <!-- Execute Analysis Button -->
                <button type="submit" class="w-full bg-white hover:bg-[#f8faf9] active:bg-[#eef4f0] text-[#174c35] font-semibold text-sm py-2.5 px-4 rounded-lg border border-[#c2d4c8] shadow-sm transition flex items-center justify-center gap-2 cursor-pointer">
                    <span>▶</span> Execute Analysis
                </button>
            </form>
        </div>

        <div class="mt-8 pt-4 border-t border-[#d0dfd5] text-xs text-[#61756a]">
            <p class="font-medium text-[#174c35]">Streamlit App Preview</p>
            <p class="mt-1">Adjust parameters above and click <strong>Execute Analysis</strong> to update the dashboard view.</p>
        </div>
    </aside>

    <!-- MAIN CONTENT AREA -->
    <main class="flex-1 min-w-0 px-5 sm:px-8 lg:px-12 py-8 max-w-[1440px] mx-auto">

        <!-- 5. DASHBOARD TITLE -->
        <header>
            <div class="main-title">🌍 Urban Air Quality Dashboard</div>
            <div class="subtitle">Air quality analysis and atmospheric trajectory monitoring</div>
        </header>

        <!-- 4. BACKEND FALLBACK WARNING (st.warning) -->
        <div class="bg-[#fff8dc] border border-[#f5e396] text-[#7a5d00] px-4 py-3.5 rounded-lg mb-4 text-sm flex items-start gap-3 shadow-xs">
            <span class="text-base leading-none mt-0.5">⚠️</span>
            <div>
                Backend unavailable. Showing demonstration data instead. Reason: <code class="bg-[#f7ecc0] px-1.5 py-0.5 rounded text-xs font-mono">ModuleNotFoundError: No module named 'backend'</code>
            </div>
        </div>

        <!-- 7. CAPTIONS -->
        <div class="space-y-1 mb-7">
            <p id="status-caption" class="text-xs sm:text-sm text-[#61756a]">
                📍 Station: Shivajinagar &nbsp;|&nbsp; 📅 Date: 2026-12-07 &nbsp;|&nbsp; ⏱ Duration: 6 hours
            </p>
            <p class="text-xs sm:text-sm text-[#61756a]">
                Data source: Mock demonstration data
            </p>
        </div>

        <!-- 8. FOUR METRIC CARDS -->
        <section class="mb-8">
            <div class="section-heading">Air Quality Indicators</div>
            <div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
                <div class="metric-card">
                    <div class="metric-label">Peak PM2.5</div>
                    <div class="metric-value">85</div>
                    <div class="metric-label">µg/m³</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">CAMS SO2</div>
                    <div class="metric-value">12</div>
                    <div class="metric-label">µg/m³</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">CAMS NO2</div>
                    <div class="metric-value">24</div>
                    <div class="metric-label">µg/m³</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Boundary Layer Height</div>
                    <div class="metric-value">650</div>
                    <div class="metric-label">metres</div>
                </div>
            </div>
        </section>

        <!-- 9. TRAJECTORY TABLE AND MAP -->
        <section class="mb-8">
            <div class="section-heading">Atmospheric Back-Trajectory Analysis</div>

            <!-- 1 : 1.5 Ratio Grid on Desktop -->
            <div class="grid grid-cols-1 lg:grid-cols-12 gap-7 items-start">

                <!-- 10. LEFT SIDE: COORDINATES TABLE (5 cols ~ 1 part) -->
                <div class="lg:col-span-5">
                    <h3 class="text-lg font-bold text-[#174c35] mb-3 flex items-center gap-2">
                        <span>📋</span> Trajectory Coordinates
                    </h3>
                    <div class="st-dataframe-container overflow-x-auto">
                        <table class="w-full st-dataframe border-collapse">
                            <thead>
                                <tr>
                                    <th>Hours Ago</th>
                                    <th>Latitude</th>
                                    <th>Longitude</th>
                                </tr>
                            </thead>
                            <tbody id="trajectory-table-body">
                                <!-- Populated dynamically by JS -->
                            </tbody>
                        </table>
                    </div>
                </div>

                <!-- 11. RIGHT SIDE: INTERACTIVE MAP (7 cols ~ 1.5 parts) -->
                <div class="lg:col-span-7">
                    <h3 class="text-lg font-bold text-[#174c35] mb-3 flex items-center gap-2">
                        <span>🗺️</span> Pune Trajectory Path Map
                    </h3>
                    <div class="relative rounded-xl overflow-hidden border border-[#d6e2da] shadow-sm bg-white">
                        <div id="trajectory-map" class="w-full h-[460px] z-10"></div>
                        <!-- Plotly-style Bottom-Left Legend Overlay -->
                        <div class="map-legend absolute bottom-3 left-3 z-20 pointer-events-none">
                            <div class="flex items-center gap-1.5">
                                <span class="inline-block w-4 h-1 bg-[#269b65] rounded relative">
                                    <span class="w-2 h-2 bg-[#269b65] rounded-full absolute -top-0.5 left-1"></span>
                                </span>
                                <span>Trajectory Path</span>
                            </div>
                            <div class="flex items-center gap-1.5">
                                <span class="inline-block w-3 h-3 bg-[#e34b4b] rounded-full"></span>
                                <span id="legend-endpoint-label">Endpoint (Shivajinagar)</span>
                            </div>
                        </div>
                    </div>
                </div>

            </div>
        </section>

        <!-- 12. FOOTER -->
        <hr class="border-t border-[#d8e3dc] mt-10">
        <footer class="footer">
            Urban Air Quality Index Analysis and Forecasting<br>
            Prototype Dashboard | Environmental Monitoring
        </footer>

    </main>

    <script>
        // Pune City Center & Station Coordinates matching Python dictionary
        const PUNE_CENTER = { lat: 18.5204, lon: 73.8567 };

        const STATION_COORDS = {
            "Shivajinagar": { lat: 18.5308, lon: 73.8475 },
            "Hadapsar":     { lat: 18.5089, lon: 73.9259 },
            "Katraj":       { lat: 18.4529, lon: 73.8652 },
            "Kothrud":      { lat: 18.5074, lon: 73.8077 },
            "Bhosari":      { lat: 18.6298, lon: 73.8478 },
            "Pimpri":       { lat: 18.6279, lon: 73.8009 }
        };

        // Full 12-hour Mock Trajectory Dataset from Python script
        const fullMockTrajectory = [
            { hoursAgo: 12, lat: 18.70, lon: 73.65 },
            { hoursAgo: 11, lat: 18.68, lon: 73.67 },
            { hoursAgo: 10, lat: 18.66, lon: 73.69 },
            { hoursAgo: 9,  lat: 18.64, lon: 73.71 },
            { hoursAgo: 8,  lat: 18.62, lon: 73.73 },
            { hoursAgo: 7,  lat: 18.60, lon: 73.75 },
            { hoursAgo: 6,  lat: 18.59, lon: 73.77 },
            { hoursAgo: 5,  lat: 18.58, lon: 73.78 },
            { hoursAgo: 4,  lat: 18.57, lon: 73.80 },
            { hoursAgo: 3,  lat: 18.56, lon: 73.81 },
            { hoursAgo: 2,  lat: 18.55, lon: 73.82 },
            { hoursAgo: 1,  lat: 18.54, lon: 73.83 },
            { hoursAgo: 0,  lat: 18.52, lon: 73.85 }
        ];

        // DOM Elements
        const form = document.getElementById('analysis-form');
        const stationSelect = document.getElementById('station-select');
        const dateInput = document.getElementById('date-input');
        const durationSlider = document.getElementById('duration-slider');
        const sliderValDisplay = document.getElementById('slider-val-display');
        const statusCaption = document.getElementById('status-caption');
        const tableBody = document.getElementById('trajectory-table-body');
        const legendEndpointLabel = document.getElementById('legend-endpoint-label');

        // Mobile Sidebar Controls
        const sidebar = document.getElementById('sidebar');
        const mobileMenuBtn = document.getElementById('mobile-menu-btn');
        const closeSidebarBtn = document.getElementById('close-sidebar-btn');
        const backdrop = document.getElementById('sidebar-backdrop');

        function toggleSidebar(open) {
            if (open) {
                sidebar.classList.remove('-translate-x-full');
                backdrop.classList.remove('hidden');
            } else {
                sidebar.classList.add('-translate-x-full');
                backdrop.classList.add('hidden');
            }
        }

        mobileMenuBtn.addEventListener('click', () => toggleSidebar(true));
        closeSidebarBtn.addEventListener('click', () => toggleSidebar(false));
        backdrop.addEventListener('click', () => toggleSidebar(false));

        // Update slider badge live while dragging (matches Streamlit slider behavior)
        durationSlider.addEventListener('input', (e) => {
            sliderValDisplay.textContent = e.target.value;
        });

        // Pune Metropolitan Region Bounding Box (lat 18.35 to 18.75, lon 73.60 to 74.10)
        const puneBounds = L.latLngBounds(
            L.latLng(18.35, 73.60),
            L.latLng(18.75, 74.10)
        );

        // Initialize Leaflet Map focused tightly on Pune city limits (zoom 11.5–12)
        let map = L.map('trajectory-map', {
            zoomControl: true,
            zoomSnap: 0.5,
            minZoom: 10.5,
            maxBounds: puneBounds,
            maxBoundsViscosity: 0.85
        }).setView([STATION_COORDS["Shivajinagar"].lat, STATION_COORDS["Shivajinagar"].lon], 11.5);

        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '&copy; OpenStreetMap contributors'
        }).addTo(map);

        let trajectoryLayerGroup = L.layerGroup().addTo(map);

        // Render Table and Map based on selected parameters
        function updateDashboard(station, analysisDate, duration) {
            // Update caption and map legend label
            statusCaption.innerHTML = `📍 Station: ${station} &nbsp;|&nbsp; 📅 Date: ${analysisDate} &nbsp;|&nbsp; ⏱ Duration: ${duration} hours`;
            legendEndpointLabel.textContent = `Endpoint (${station})`;

            // Filter trajectory: 0 <= Hours Ago <= duration, sorted descending (oldest to newest)
            const filtered = fullMockTrajectory
                .filter(pt => pt.hoursAgo >= 0 && pt.hoursAgo <= duration)
                .sort((a, b) => b.hoursAgo - a.hoursAgo);

            // Render Table Rows
            tableBody.innerHTML = '';
            filtered.forEach(pt => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${pt.hoursAgo}</td>
                    <td>${pt.lat.toFixed(4)}</td>
                    <td>${pt.lon.toFixed(4)}</td>
                `;
                tableBody.appendChild(tr);
            });

            // Clear previous map layers
            trajectoryLayerGroup.clearLayers();

            if (filtered.length > 0) {
                const latLngs = filtered.map(pt => [pt.lat, pt.lon]);

                // Draw green path line (#269b65, width 4)
                L.polyline(latLngs, {
                    color: '#269b65',
                    weight: 4,
                    opacity: 0.95
                }).addTo(trajectoryLayerGroup);

                // Draw historical points (#269b65)
                filtered.forEach(pt => {
                    const marker = L.circleMarker([pt.lat, pt.lon], {
                        radius: 5.5,
                        fillColor: '#269b65',
                        color: '#269b65',
                        weight: 1,
                        fillOpacity: 1
                    });

                    marker.bindTooltip(
                        `<div style="font-family: Inter, sans-serif; font-size: 12px;">
                            Latitude: ${pt.lat.toFixed(4)}<br>
                            Longitude: ${pt.lon.toFixed(4)}<br>
                            ${pt.hoursAgo} hours ago
                        </div>`,
                        { direction: 'top' }
                    );

                    marker.addTo(trajectoryLayerGroup);
                });

                // Draw Current Endpoint (latest point: Hours Ago = 0, red #e34b4b, size 16px diameter)
                const latestPoint = filtered[filtered.length - 1];
                const endpointMarker = L.circleMarker([latestPoint.lat, latestPoint.lon], {
                    radius: 8,
                    fillColor: '#e34b4b',
                    color: '#ffffff',
                    weight: 1.5,
                    fillOpacity: 1
                });

                endpointMarker.bindTooltip(
                    `<div style="font-family: Inter, sans-serif; font-size: 12px;">
                        <strong>${station} Endpoint</strong><br>
                        Latitude: ${latestPoint.lat.toFixed(4)}<br>
                        Longitude: ${latestPoint.lon.toFixed(4)}
                    </div>`,
                    { direction: 'top' }
                );

                endpointMarker.addTo(trajectoryLayerGroup);

                // Smoothly focus and center map on the selected Pune station (zoom 11.5)
                const focusCoords = STATION_COORDS[station] || PUNE_CENTER;
                map.flyTo([focusCoords.lat, focusCoords.lon], 11.5, {
                    animate: true,
                    duration: 0.8
                });
            }
        }

        // Form Submit Handler (matches st.form_submit_button)
        form.addEventListener('submit', (e) => {
            e.preventDefault();
            const station = stationSelect.value;
            const analysisDate = dateInput.value || '2026-12-07';
            const duration = parseInt(durationSlider.value, 10);

            updateDashboard(station, analysisDate, duration);

            // Close mobile sidebar if open
            if (window.innerWidth < 1024) {
                toggleSidebar(false);
            }
        });

        // Initial Render on Page Load
        window.addEventListener('load', () => {
            updateDashboard(
                stationSelect.value,
                dateInput.value,
                parseInt(durationSlider.value, 10)
            );
            setTimeout(() => map.invalidateSize(), 150);
        });
    </script>
</body>
</html>
