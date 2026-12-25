// Wires the demo controls to Python functions in py/demos.py.
const { lineChart, heatmap, tileMap, tileLegend, scene3d } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);

function runner(btnId, fn) {
  const b = $(btnId);
  b.addEventListener('click', async () => {
    const label = b.textContent; b.textContent = 'Running…'; b.disabled = true;
    try { await new Promise(r => setTimeout(r, 30)); await fn(); }
    catch (e) { console.error(e); document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = 'Error: ' + e.message); }
    finally { b.textContent = label; b.disabled = false; }
  });
}
const kpi = (id, items) => $(id).innerHTML = items.map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');

runner('pl-run', async () => {
  const r = await pgCall('pathloss', { scenario: $('pl-scen').value, fc_ghz: num('pl-fc'), h_ut: num('pl-h') });
  lineChart($('pl-c1'), { xLog: true, xLabel: '2-D distance (m)', yLabel: 'Path loss (dB)', unit: 'dB', series: [
    { name: 'LOS', x: r.d, y: r.los }, { name: 'NLOS', x: r.d, y: r.nlos }, { name: 'Free space', x: r.d, y: r.fspl, dash: true, color: '#9aa3ae' }] });
  lineChart($('pl-c2'), { xLog: true, xLabel: '2-D distance (m)', yLabel: 'P(LOS)', yRange: [0, 1.02], series: [{ name: 'P(LOS)', x: r.d, y: r.p_los }] });
});

runner('dr-run', async () => {
  const r = await pgCall('drive', { scenario: $('dr-scen').value, fc_ghz: num('dr-fc'), speed: num('dr-v'), distance: num('dr-len'), start: num('dr-d'), seed: num('dr-seed') });
  kpi('dr-kpi', [[r.state, 'link state'], [r.loss_db + ' dB', 'path loss + shadowing'], [r.ds_ns + ' ns', 'rms delay spread'], [r.n_paths, 'paths'], [r.fd_max + ' Hz', 'max Doppler'], [r.n_snap, 'snapshots']]);
  lineChart($('dr-c1'), { xLabel: 'Position on track (m)', yLabel: 'Power (dB)', unit: 'dB', series: [
    { name: 'Narrowband', x: r.s, y: r.narrowband }, { name: 'Wideband', x: r.s, y: r.wideband }] });
  heatmap($('dr-c2'), { z: r.heatmap, x: r.f_mhz, y: r.hm_s, xLabel: 'Frequency offset (MHz)', yLabel: 'Position (m)', unit: 'dB', floor: 40 });
  lineChart($('dr-c3'), { xLabel: 'Excess delay (ns)', yLabel: 'Relative power (dB)', unit: 'dB', yRange: [Math.min(...r.pdp_db) - 3, 1], series: [{ name: 'Paths', x: r.pdp_tau, y: r.pdp_db, stems: true }] });
  lineChart($('dr-c4'), { xLabel: 'Doppler frequency (Hz)', yLabel: 'Relative power (dB)', unit: 'dB', yRange: [-50, 2], series: [{ name: 'Doppler', x: r.doppler_hz, y: r.doppler_db }] });
});

runner('an-run', async () => {
  const r = await pgCall('antenna', { rows: num('an-r'), cols: num('an-c'), element: $('an-e').value, tilt: num('an-t'), spacing: num('an-s') });
  kpi('an-kpi', [[r.peak + ' dBi', 'peak gain']]);
  lineChart($('an-c1'), { xLabel: 'Zenith angle (deg)', yLabel: 'Gain (dBi)', unit: 'dBi', yRange: [-40, Math.ceil(r.peak / 5) * 5 + 2], series: [{ name: 'Gain', x: r.theta, y: r.elevation }] });
  lineChart($('an-c2'), { xLabel: 'Azimuth (deg)', yLabel: 'Gain (dBi)', unit: 'dBi', yRange: [-40, Math.ceil(r.peak / 5) * 5 + 2], series: [{ name: 'Gain', x: r.phi, y: r.azimuth }] });
});

runner('ca-run', async () => {
  const [scen, fc, rel] = $('ca-case').value.split('|');
  const r = await pgCall('calibration', { scenario: scen, fc_ghz: parseFloat(fc), n_ue: num('ca-n'), release: parseInt(rel) });
  const p = r.percentiles.map(v => v / 100);
  const med = m => r[m].propagon[9].toFixed(1) + (r[m].ref ? ' / ' + r[m].ref[9].toFixed(1) : '');
  kpi('ca-kpi', [[med('coupling_loss') + ' dB', 'median coupling loss, Propagon / 3GPP'], [med('geometry') + ' dB', 'median geometry'], [(100 * r.los_fraction).toFixed(0) + ' %', 'LOS users']]);
  const cdf = (id, m, xl, unit) => lineChart($(id), { xLabel: xl, yLabel: 'CDF', unit: '', yRange: [0, 1], series: [
    { name: 'Propagon', x: r[m].propagon, y: p }, ...(r[m].ref ? [{ name: '3GPP average', x: r[m].ref, y: p, dash: true, color: '#e76624' }] : [])] });
  cdf('ca-c1', 'coupling_loss', 'Coupling loss (dB)'); cdf('ca-c2', 'geometry', 'Geometry (dB)');
  cdf('ca-c3', 'ds', 'Delay spread (ns)'); cdf('ca-c4', 'asa', 'ASA (deg)');
});

runner('fa-run', async () => {
  const r = await pgCall('factory', { variant: $('fa-v').value, fc_ghz: num('fa-fc'), seed: num('fa-seed') });
  kpi('fa-kpi', [[(100 * r.los_fraction).toFixed(0) + ' %', 'of the floor has LOS to its server'], [r.median_power + ' dBm', 'median best-server power'], [r.geom_cdf[9].toFixed(1) + ' dB', 'median geometry'], [r.h_bs + ' m', 'BS height'], [(100 * r.r).toFixed(0) + ' % / ' + r.d_clutter + ' m / ' + r.h_c + ' m', 'clutter density / size / height']]);
  const pts = { x: r.bs_x, y: r.bs_y, name: 'Base station' };
  heatmap($('fa-c1'), { z: r.power, x: r.x, y: r.y, xLabel: 'x (m)', yLabel: 'y (m)', unit: 'dBm', floor: 40, points: pts });
  heatmap($('fa-c2'), { z: r.los_map, x: r.x, y: r.y, xLabel: 'x (m)', yLabel: 'y (m)', unit: '', points: pts });
  heatmap($('fa-c3'), { z: r.geometry, x: r.x, y: r.y, xLabel: 'x (m)', yLabel: 'y (m)', unit: 'dB', points: pts });
  lineChart($('fa-c4'), { xLabel: 'Geometry (dB)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'InF-' + $('fa-v').value, x: r.geom_cdf, y: r.geom_cdf.map((_, i) => (i + 1) * 0.05) }] });
});

runner('ld-run', async () => {
  const r = await pgCall('long_drive', { scenario: $('ld-scen').value, carriers: $('ld-fc').value, distance: num('ld-len'), offset: num('ld-off'), segment_length: num('ld-seg'), seed: num('ld-seed') });
  kpi('ld-kpi', [[r.n_segments, 'segments'], [r.los_segments, 'LOS segments'], [r.fc_ghz.join(' / ') + ' GHz', 'carriers'], [r.n_snap, 'snapshots']]);
  const ser = (k) => r.fc_ghz.map((f, i) => ({ name: f + ' GHz', x: r.s, y: r[k][i] }));
  lineChart($('ld-c1'), { xLabel: 'Position along the road (m)', yLabel: 'Power (dBm)', unit: 'dBm', series: ser('power') });
  lineChart($('ld-c2'), { xLabel: 'Position along the road (m)', yLabel: 'LOS weight', yRange: [0, 1.02], series: [{ name: 'LOS weight', x: r.s, y: r.los_weight }] });
  lineChart($('ld-c3'), { xLabel: 'Position along the road (m)', yLabel: 'Delay spread (ns)', unit: 'ns', series: ser('ds_ns') });
  $('ld-seg-list').innerHTML = '<table><thead><tr><th>#</th><th>From (m)</th><th>To (m)</th><th>State</th></tr></thead><tbody>' +
    r.segments.map((g, i) => `<tr><td>${i + 1}</td><td>${g.start}</td><td>${g.stop}</td><td class="${g.state === 'LOS' ? 'los' : ''}">${g.state}</td></tr>`).join('') + '</tbody></table>';
});

runner('vv-run', async () => {
  const r = await pgCall('v2v', { fc_ghz: num('vv-fc'), v_tx: num('vv-vt'), v_rx: num('vv-vr'), gap: num('vv-gap'), seed: num('vv-seed') });
  kpi('vv-kpi', [[r.state, 'link state'], [r.fd_max + ' Hz', 'max Doppler, both moving'], [r.fd_rx + ' Hz', 'max Doppler, TX parked'], [r.n_paths, 'paths'], [r.loss_db + ' dB', 'path loss + shadowing']]);
  lineChart($('vv-c1'), { xLabel: 'Doppler frequency (Hz)', yLabel: 'Relative power (dB)', unit: 'dB', yRange: [-50, 2], series: [
    { name: 'Both moving', x: r.fd, y: r.both_db }, { name: 'TX parked', x: r.fd, y: r.one_db }] });
  lineChart($('vv-c2'), { xLabel: 'Time (ms)', yLabel: 'Power (dBm)', unit: 'dBm', series: [
    { name: 'Both moving', x: r.t_ms, y: r.both_pw }, { name: 'TX parked', x: r.t_ms, y: r.one_pw }] });
});

runner('st-run', async () => {
  const r = await pgCall('subthz', { humidity: num('st-h'), temperature_c: num('st-t'), carriers: $('st-fc').value, scenario: $('st-scen').value, max_distance: num('st-d') });
  kpi('st-kpi', [[r.peak60 + ' dB/km', 'at 60 GHz (oxygen)'], [r.peak183 + ' dB/km', 'at 183 GHz (water)'], ...r.budget.map(b => [b.gamma + ' dB/km', 'at ' + b.fc + ' GHz'])]);
  lineChart($('st-c1'), { xLog: true, yLog: true, xLabel: 'Frequency (GHz)', yLabel: 'Attenuation (dB/km)', unit: 'dB/km', yRange: [1e-3, 100], series: [
    { name: 'Total', x: r.f, y: r.total }, { name: 'Oxygen', x: r.f, y: r.oxygen }, { name: 'Water vapour', x: r.f, y: r.water }] });
  const C = ['#338ced', '#e76624', '#00a888'];
  lineChart($('st-c2'), { xLog: true, xLabel: '2-D distance (m)', yLabel: 'Received power (dBm)', unit: 'dBm', series: r.budget.flatMap((b, i) => [
    { name: b.fc + ' GHz', x: r.d, y: b.with_abs, color: C[i] }, { name: b.fc + ' GHz, no absorption', x: r.d, y: b.no_abs, color: C[i], dash: true }]) });
});

runner('ri-run', async () => {
  const r = await pgCall('ris', { n: num('ri-n'), fc_ghz: num('ri-fc'), profile: $('ri-p').value, bits: num('ri-b'), target_x: num('ri-x'), target_y: num('ri-y'), blocked: $('ri-blk').value === '1' });
  kpi('ri-kpi', [[r.target_power + ' dBm', 'at the target through the RIS'], [r.cells, 'cells'], [r.size_cm + ' cm', 'surface size'], [r.fraunhofer + ' m', 'far-field distance'], [r.d_bs + ' / ' + r.d_ue + ' m', 'BS-RIS / RIS-target']]);
  heatmap($('ri-c1'), { z: r.power, x: r.x, y: r.y, xLabel: 'x (m)', yLabel: 'y (m)', unit: 'dBm', floor: 40, points: { x: r.marks.x, y: r.marks.y, name: 'BS, RIS and target' } });
  lineChart($('ri-c2'), { xLabel: 'x (m)', yLabel: 'Power (dBm)', unit: 'dBm', yRange: [Math.max(...r.cuts['Focused']) - 50, Math.max(...r.cuts['Focused']) + 3], series: Object.keys(r.cuts).map(k => ({ name: k, x: r.cut_x, y: r.cuts[k] })) });
});

runner('xl-run', async () => {
  const r = await pgCall('xlmimo', { n: num('xl-n'), fc_ghz: num('xl-fc'), focus_m: num('xl-f'), angle_deg: num('xl-a'), fraction: num('xl-v'), corr_m: num('xl-c'), seed: num('xl-seed') });
  kpi('xl-kpi', [[r.aperture + ' m', 'aperture'], [r.rayleigh + ' m', 'Rayleigh distance'], [r.depth[0] + ' to ' + r.depth[1] + ' m', '3 dB focal depth'], [r.state, 'link state (right chart)']]);
  lineChart($('xl-c1'), { xLog: true, xLabel: 'Distance from the array (m)', yLabel: 'Gain vs ideal (dB)', unit: 'dB', yRange: [-30, 2], series: [
    { name: 'Near-field focus', x: r.r, y: r.near }, { name: 'Far-field beam', x: r.r, y: r.far }] });
  lineChart($('xl-c2'), { xLabel: 'Element position along the array (m)', yLabel: 'Power (dB)', unit: 'dB', series: Object.keys(r.elem).map(k => ({ name: k, x: r.elem_y, y: r.elem[k] })) });
});

runner('f3-run', async () => {
  const r = await pgCall('fr3', { scenario: $('f3-scen').value, fc_ghz: num('f3-fc'), vegetation: $('f3-veg').value, h_ut: num('f3-h'), seed: num('f3-seed') });
  kpi('f3-kpi', [[r.median_ds + ' ns', 'median simulated delay spread'], [(100 * r.los_share).toFixed(0) + ' %', 'LOS links'], [r.o2i['low-A'] + ' / ' + r.o2i.low + ' / ' + r.o2i.high + ' dB', 'mean O2I wall loss: low-A / low / high'], ['v' + r.version, 'Propagon']]);
  const C = { LOS: '#338ced', NLOS: '#e76624' };
  const ser = key => Object.keys(r.curves).map(k => ({ name: k, x: r.f, y: r.curves[k][key], color: C[k.split(' ')[0]], dash: k.includes('Rel-18') }));
  lineChart($('f3-c1'), { xLabel: 'Carrier (GHz)', yLabel: 'Median DS (ns)', unit: 'ns', series: ser('ds') });
  lineChart($('f3-c2'), { xLabel: 'Carrier (GHz)', yLabel: 'Median ASA (deg)', unit: 'deg', series: ser('asa') });
  lineChart($('f3-c3'), { xLog: true, xLabel: '2-D distance (m)', yLabel: 'P(LOS)', yRange: [0, 1.02], series: Object.keys(r.plos).map(k => ({ name: 'Vegetation: ' + k, x: r.d, y: r.plos[k] })) });
  lineChart($('f3-c4'), { xLabel: 'Delay spread (ns)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: $('f3-scen').value + ' at ' + num('f3-fc') + ' GHz', x: r.ds_cdf, y: r.cdf }] });
});

runner('nt-run', async () => {
  const r = await pgCall('ntn', { environment: $('nt-env').value, band: $('nt-band').value, altitude_km: num('nt-alt'), max_elevation: num('nt-el'), seed: num('nt-seed') });
  const losShare = r.los.reduce((a, b) => a + b, 0) / r.los.length;
  kpi('nt-kpi', [['±' + r.max_doppler + ' kHz', 'max Doppler (above 10 deg)'], [r.doppler_rate + ' Hz/s', 'max Doppler rate'], [r.duration + ' min', 'pass above 10 deg'], [(100 * losShare).toFixed(0) + ' %', 'time in LOS'], [r.faraday + ' deg', 'Faraday rotation'], ['v' + r.version, 'Propagon']]);
  lineChart($('nt-c1'), { xLabel: 'Time from closest approach (s)', yLabel: 'Gain (dB)', unit: 'dB', series: [{ name: 'channel gain', x: r.t, y: r.gain }] });
  lineChart($('nt-c2'), { xLabel: 'Time from closest approach (s)', yLabel: 'Doppler (kHz)', unit: 'kHz', series: [{ name: 'Doppler', x: r.t, y: r.doppler }] });
  lineChart($('nt-c3'), { xLabel: 'Elevation (deg)', yLabel: 'Path loss (dB)', unit: 'dB', series: [{ name: 'free space', x: r.e, y: r.fspl, dash: true }, { name: 'LOS (+gas, scint.)', x: r.e, y: r.los_pl }, { name: 'NLOS (+clutter)', x: r.e, y: r.nlos_pl }] });
  const nm = { dense_urban: 'Dense urban', urban: 'Urban', suburban_rural: 'Suburban / rural' };
  lineChart($('nt-c4'), { xLabel: 'Elevation (deg)', yLabel: 'P(LOS)', yRange: [0, 1.02], series: Object.keys(r.plos).map(k => ({ name: nm[k], x: r.e, y: r.plos[k] })) });
});

async function overpassFetch(lat, lon, radius) {
  const r = Math.round(radius), q = `[out:json][timeout:60];(way["building"](around:${r},${lat},${lon});way["building:part"](around:${r},${lat},${lon});relation["building"]["type"="multipolygon"](around:${r},${lat},${lon}););out geom;`;
  const res = await fetch('https://overpass-api.de/api/interpreter', { method: 'POST', body: 'data=' + encodeURIComponent(q), headers: { 'Content-Type': 'application/x-www-form-urlencoded' } });
  if (!res.ok) throw new Error('OpenStreetMap download failed (' + res.status + '), try again in a minute');
  return await res.text();
}
$('sm-src') && $('sm-src').addEventListener('change', () => { $('sm-sc').value = $('sm-src').value === 'chicago' ? 'UMa' : 'UMi'; });
runner('sm-run', async () => {
  let src = $('sm-src').value;
  if (src.startsWith('city:')) { const [la, lo] = src.slice(5).split(',').map(Number); $('sm-lat').value = la; $('sm-lon').value = lo; src = 'live'; }
  const kw = { source: src, bs_h: num('sm-h'), fc_ghz: num('sm-fc'), scenario: $('sm-sc').value, res: num('sm-res'), seed: num('sm-seed'), radius: num('sm-rad') };
  if (src === 'live') { kw.lat = num('sm-lat'); kw.lon = num('sm-lon'); kw.osm_text = await overpassFetch(kw.lat, kw.lon, num('sm-rad')); }
  const r = await pgCall('sitemap', kw);
  kpi('sm-kpi', [[r.n_buildings, 'buildings'], [r.n_tri, 'triangles'], [r.los_pct + ' %', 'outdoor area in LOS'], [r.in_pct + ' %', 'area inside buildings'], [r.mean_h + ' m', 'mean building height'], [r.t_ms + ' ms', 'map + ' + r.n_rays + ' LOS rays'], ['v' + r.version, 'Propagon']]);
  const hb = r.home != null ? r.buildings[r.home] : null;
  scene3d($('sm-c1'), { buildings: r.buildings, tx: r.tx, txLabel: 'BS ' + r.tx[2] + ' m', az: hb ? -145 : undefined, zoom: hb ? 1.9 : 1, center: hb ? [hb.x[0], hb.y[0] + 60] : null,
    caption: r.label + (r.home != null ? ' · © OpenStreetMap contributors, Overture Maps Foundation' : ' · © OpenStreetMap contributors'),
    logo: hb ? { black: '../assets/juliaspace-logo-black.png', white: '../assets/juliaspace-logo-white.png' } : null,
    pin: hb ? { x: hb.x.reduce((a, b) => a + b) / hb.x.length, y: hb.y.reduce((a, b) => a + b) / hb.y.length, z: hb.h, label: "JuliaSpace's home · 1130 S Michigan Ave, Chicago" } : null });
  heatmap($('sm-c2'), { z: r.pl, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', reverse: true, polys: r.polys, nullLabel: 'inside a building', points: { x: [r.tx[0]], y: [r.tx[1]], name: 'base station' }, height: 420 });
  lineChart($('sm-c3'), { xLabel: 'Distance from the BS (m)', yLabel: 'LOS probability', yRange: [0, 1], series: [{ name: 'this map (ray cast)', x: r.d, y: r.share }, { name: '3GPP ' + r.scenario + ' formula', x: r.d, y: r.p3gpp, dash: true }] });
});

runner('rt-run', async () => {
  const r = await pgCall('raytrace', { bs: $('rt-bs').value, fc_ghz: num('rt-fc'), max_depth: num('rt-d'), diffraction: $('rt-df').value === '1', scattering: $('rt-sc').value === '1', radius: num('rt-r'), res: num('rt-res'), probe_x: num('rt-px'), probe_y: num('rt-py') });
  const k = r.by_kind;
  kpi('rt-kpi', [[r.mean_paths, 'paths per location'], [k.reflection, 'reflected paths'], [k.diffraction, 'diffracted paths'], [r.los_pct + ' %', 'locations in LOS'], [r.nopath_pct + ' %', 'locations without a path'], [r.t_ms + ' ms', r.n_rx + ' locations traced'], ['v' + r.version, 'Propagon']]);
  const hb = r.buildings[r.home];
  scene3d($('rt-c1'), { buildings: r.buildings, tx: r.tx, txLabel: 'BS ' + r.tx[2] + ' m', az: -145, zoom: 1.05, el: 30, center: [(r.tx[0] + r.probe[0]) / 2, (r.tx[1] + r.probe[1]) / 2, r.tx[2] / 2],
    rays: r.rays, probe: r.probe, probeLabel: r.probe_gain == null ? 'UE: no path' : 'UE ' + r.probe_gain + ' dB',
    logo: { black: '../assets/juliaspace-logo-black.png', white: '../assets/juliaspace-logo-white.png' },
    pin: { x: hb.x.reduce((a, b) => a + b) / hb.x.length, y: hb.y.reduce((a, b) => a + b) / hb.y.length, z: hb.h, label: "JuliaSpace's home" },
    caption: 'Chicago, 1130 S Michigan Ave · © OpenStreetMap contributors, Overture Maps Foundation' });
  heatmap($('rt-c2'), { z: r.gain, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', polys: r.polys, nullLabel: 'inside a building or no path', points: { x: [r.tx[0], r.probe[0]], y: [r.tx[1], r.probe[1]], name: 'BS and user' }, height: 420 });
  const nm = { LOS: 'line of sight', reflection: 'reflection', diffraction: 'diffraction', penetration: 'penetration', scattering: 'scattering' };
  const col = { LOS: '#ffffff', reflection: '#fbb315', diffraction: '#ff6b6b', penetration: '#9b8cff', scattering: '#5fd3a5' };
  lineChart($('rt-c3'), { xLabel: 'Delay (ns)', yLabel: 'Path gain (dB)', unit: 'dB', series: Object.keys(r.pdp).map(kk => ({ name: nm[kk], x: r.pdp[kk].x, y: r.pdp[kk].y, stems: true, color: col[kk] })) });
  const li = r.sc_los.map((b, i) => b ? i : -1).filter(i => i >= 0), ni = r.sc_los.map((b, i) => b ? -1 : i).filter(i => i >= 0);
  lineChart($('rt-c4'), { xLabel: 'Horizontal distance from the BS (m)', yLabel: 'Path gain (dB)', unit: 'dB', series: [
    { name: 'ray traced, LOS', x: li.map(i => r.sc_d[i]), y: li.map(i => r.sc_g[i]), scatter: true, color: '#ffffff' },
    { name: 'ray traced, NLOS', x: ni.map(i => r.sc_d[i]), y: ni.map(i => r.sc_g[i]), scatter: true, color: '#ff6b6b' },
    { name: '3GPP UMa LOS', x: r.pl_d, y: r.pl_los, dash: true, color: '#cfd6df' },
    { name: '3GPP UMa NLOS', x: r.pl_d, y: r.pl_nlos, dash: true, color: '#ff9f9f' }] });
});

runner('tr-run', async () => {
  const r = await pgCall('terrain', { fc_ghz: num('tr-fc'), mast_h: num('tr-h'), rx_h: num('tr-rh'), k_factor: num('tr-k'), res: num('tr-res'), rx_x: num('tr-px'), rx_y: num('tr-py'), wall: $('tr-w').value, wall_mm: num('tr-t') });
  kpi('tr-kpi', [[r.relief + ' m', 'relief in the area'], [r.los_pct + ' %', 'locations with terrain line of sight'], [r.loss_med + ' dB', 'median terrain loss'], [r.loss_p90 + ' dB', '90 % terrain loss'], [r.prof_lb + ' dB', 'loss on the profile'], [r.n_itu, 'ITU-R P.2040 material classes'], [r.t_ms + ' ms', r.n_rx + ' profiles'], ['v' + r.version, 'Propagon']]);
  const pts = { x: [r.tx[0], r.rx[0]], y: [r.tx[1], r.rx[1]], name: 'mast and profile end' };
  heatmap($('tr-c1'), { z: r.elev, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'm', points: pts, height: 400 });
  heatmap($('tr-c2'), { z: r.loss, x: r.gx, y: r.gy, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', points: pts, height: 400 });
  heatmap($('tr-c6'), { z: r.gain, x: r.gx, y: r.gy, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', points: pts, height: 400 });
  lineChart($('tr-c3'), { xLabel: 'Distance from the mast (m)', yLabel: 'Height (m)', unit: 'm', series: [
    { name: 'ground + Earth bulge', x: r.prof_d, y: r.prof_h, color: '#8fb37a' },
    { name: 'direct ray', x: r.prof_d, y: r.prof_ray, color: '#fbb315' },
    { name: '60 % first Fresnel zone, lower edge', x: r.prof_d, y: r.prof_f1lo, dash: true, color: '#cfd6df' }] });
  lineChart($('tr-c4'), { xLabel: 'Frequency (GHz)', xLog: true, yLabel: 'Transmission loss (dB)', unit: 'dB', series: Object.keys(r.trans).map((k, i) => ({ name: k.replace('itu-', ''), x: r.fg, y: r.trans[k].map(v => v == null ? NaN : v), dash: k === 'chosen wall', color: ['#338ced', '#e76624', '#00a888', '#c8a24a', '#9b8cff', '#ffffff', '#ff6b9b'][i] })) });
  lineChart($('tr-c5'), { xLabel: 'Angle of incidence (deg)', yLabel: 'Magnitude (dB)', unit: 'dB', series: [
    { name: 'reflection TE', x: r.ang, y: r.r_te }, { name: 'reflection TM', x: r.ang, y: r.r_tm },
    { name: 'transmission TE', x: r.ang, y: r.t_te, dash: true }, { name: 'transmission TM', x: r.ang, y: r.t_tm, dash: true, color: '#c8a24a' }] });
});

runner('cv-run', async () => {
  const r = await pgCall('coverage', { engine: $('cv-e').value, fc_ghz: num('cv-fc'), power_dbm: num('cv-p'), tilt: num('cv-t'), bandwidth_mhz: num('cv-bw'), n_new: num('cv-n'), objective: $('cv-o').value, threshold: num('cv-th'), res: num('cv-res') });
  kpi('cv-kpi', [[r.cov0 + ' % → ' + r.cov1 + ' %', 'locations above the power threshold'], [r.sinr_med0 + ' → ' + r.sinr_med1 + ' dB', 'median SINR'], [r.picked.length, 'rooftop sites added'], [r.noise + ' dBm', 'noise power'], [r.t_ms + ' ms', r.n_sites + ' sites x ' + r.n_pts + ' locations'], ['v' + r.version, 'Propagon']]);
  const site = { x: [r.site[0]], y: [r.site[1]], name: 'JuliaSpace site' };
  const all = { x: [r.site[0]].concat(r.picked.map(p => p[0])), y: [r.site[1]].concat(r.picked.map(p => p[1])), name: 'JuliaSpace site and added roofs' };
  const hm = (id, z, unit, pts) => heatmap($(id), { z, x: r.x, y: r.x, xLabel: 'East (m)', yLabel: 'North (m)', unit, polys: r.polys, nullLabel: 'inside a building or no path', points: pts, height: 380 });
  hm('cv-c1', r.rx, 'dBm', site);
  hm('cv-c2', r.server.map(row => row.map(v => v == null ? null : v + 1)), '', site);
  hm('cv-c3', r.sinr, 'dB', site);
  hm('cv-c4', r.sinr_after, 'dB', all);
  const yl = { coverage: 'Share above threshold', sinr: 'Share with SINR > 0 dB', rate: 'Mean bit/s/Hz' }[r.objective];
  lineChart($('cv-c5'), { xLabel: 'Added rooftop sites', yLabel: yl, series: [{ name: 'greedy plan', x: r.hist.map((_, i) => i), y: r.hist, markers: true }] });
  lineChart($('cv-c6'), { xLabel: 'SINR (dB)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'JuliaSpace site only', x: r.cdf0, y: r.q }, { name: 'with added roofs', x: r.cdf1, y: r.q }] });
});

runner('hy-run', async () => {
  const r = await pgCall('hybrid', { scenario: $('hy-sc').value, bs: $('hy-bs').value, fc_ghz: num('hy-fc'), no_path: $('hy-np').value, n_random: num('hy-n'), seed: num('hy-seed'), probe_x: num('hy-px'), probe_y: num('hy-py'), res: num('hy-res') });
  kpi('hy-kpi', [[r.link.L_RT + ' + ' + r.link.L_RC, 'traced + random clusters at the user'], [r.probe_ds + ' ns', 'user delay spread'], [(r.probe_gain == null ? 'none' : r.probe_gain + ' dB'), 'user path gain'], [r.nopath_rt + ' % → ' + r.nopath_h + ' %', 'locations without signal'], [r.ds_med_rt + ' → ' + r.ds_med_h + ' ns', 'median delay spread'], [r.t_rt + ' + ' + r.t_h + ' ms', 'ray tracing + hybrid, ' + r.n_rx + ' locations'], ['v' + r.version, 'Propagon']]);
  lineChart($('hy-c1'), { xLabel: 'Delay (ns)', yLabel: 'Ray power (dB)', unit: 'dB', series: [{ name: 'ray-traced clusters', x: r.pdp_det.x, y: r.pdp_det.y, stems: true, color: '#fbb315' }, { name: 'random clusters', x: r.pdp_rnd.x, y: r.pdp_rnd.y, stems: true, color: '#5fd3a5' }] });
  lineChart($('hy-c2'), { xLabel: 'Arrival azimuth (deg)', yLabel: 'Ray power (dB)', unit: 'dB', series: [{ name: 'ray-traced clusters', x: r.aoa_det.x, y: r.aoa_det.y, scatter: true, color: '#fbb315' }, { name: 'random clusters', x: r.aoa_rnd.x, y: r.aoa_rnd.y, scatter: true, color: '#5fd3a5' }] });
  const pts = { x: [r.tx[0], r.probe[0]], y: [r.tx[1], r.probe[1]], name: 'BS and user' };
  heatmap($('hy-c3'), { z: r.g_rt, x: r.x, y: r.x, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', polys: r.polys, nullLabel: 'inside a building or no path', points: pts, height: 380 });
  heatmap($('hy-c4'), { z: r.g_h, x: r.x, y: r.x, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', polys: r.polys, nullLabel: 'inside a building or no path', points: pts, height: 380 });
  lineChart($('hy-c5'), { xLabel: 'Delay spread (ns)', xLog: true, yLabel: 'CDF', yRange: [0, 1], series: [
    { name: 'ray tracer', x: r.cdf_rt, y: r.q, color: '#fbb315' }, { name: 'hybrid', x: r.cdf_h, y: r.q, color: '#5fd3a5' },
    { name: '3GPP ' + r.scenario + ' LOS', x: r.cdf_3gpp_los, y: r.q, dash: true, color: '#cfd6df' }, { name: '3GPP ' + r.scenario + ' NLOS', x: r.cdf_3gpp_nlos, y: r.q, dash: true, color: '#ff9f9f' }] });
});

runner('mc-run', async () => {
  const r = await pgCall('rt_calibration', { err_x: num('mc-ex'), err_y: num('mc-ey'), sync: $('mc-sync').value === '1', noise_db: num('mc-n'), eps_scale: num('mc-s'), fc_ghz: num('mc-fc'), seed: num('mc-seed') });
  kpi('mc-kpi', [[r.err_before + ' → ' + r.err_after + ' m', 'receiver position error'], [r.loss_before + ' → ' + r.loss_after, 'PDP mismatch'], [r.scale_found + ' (true ' + r.scale_true + ')', 'concrete permittivity scale'], [r.rmse_before + ' → ' + r.rmse_after + ' dB', 'path-gain RMSE'], [r.n_traces, 'ray traces for the position'], [(r.t_map + r.t_loc + r.t_mat) + ' ms', 'total'], ['v' + r.version, 'Propagon']]);
  const rel = p => [p[0] - r.gps[0], p[1] - r.gps[1]];
  const t = rel(r.true), f = rel(r.found);
  heatmap($('mc-c1'), { z: r.loss_map, x: r.grid, y: r.grid, xLabel: 'East of logged position (m)', yLabel: 'North (m)', unit: '', nullLabel: 'outside the search radius', points: { x: [0, t[0], f[0]], y: [0, t[1], f[1]], name: 'logged, true and found position' }, height: 360 });
  lineChart($('mc-c2'), { xLabel: 'Delay (ns)', yLabel: 'Power (dB)', unit: 'dB', series: [{ name: 'measured', x: r.meas_pdp.x, y: r.meas_pdp.y, stems: true, color: '#ffffff' }, { name: 'simulated at logged position', x: r.pdp_before.x, y: r.pdp_before.y, scatter: true, color: '#ff6b6b' }, { name: 'simulated at found position', x: r.pdp_after.x, y: r.pdp_after.y, scatter: true, color: '#5fd3a5' }] });
  heatmap($('mc-c3'), { z: [[null, null], [null, null]], x: [-5, 115], y: [-35, 35], xLabel: 'East (m)', yLabel: 'North (m)', unit: '', polys: r.polys, nullLabel: 'street', points: { x: [r.tx[0], r.true[0]].concat(r.rx_pts.x), y: [r.tx[1], r.true[1]].concat(r.rx_pts.y), name: 'TX, located RX and material spots' }, height: 300 });
  lineChart($('mc-c4'), { xLabel: 'Measurement spot', yLabel: 'Simulated - measured (dB)', unit: 'dB', series: [{ name: 'library materials', x: r.err_mat_before.map((_, i) => i + 1), y: r.err_mat_before, markers: true }, { name: 'calibrated concrete', x: r.err_mat_after.map((_, i) => i + 1), y: r.err_mat_after, markers: true }] });
});

runner('ms-run', async () => {
  const r = await pgCall('statistical', { scenario: $('ms-sc').value, fc_ghz: num('ms-fc'), los: parseInt($('ms-los').value), distance: num('ms-d'), hpbw: num('ms-bw'), person_m: num('ms-p'), rain_mmh: num('ms-r'), foliage_m: num('ms-fo'), seed: num('ms-seed') });
  kpi('ms-kpi', [[r.pl + ' dB', 'path loss (PLE ' + r.n + ', shadowing ' + r.sigma + ' dB)'], [r.clusters + ' / ' + r.subpaths, 'time clusters / paths'], [r.lobes.join(' / '), 'departure / arrival lobes'], [r.ds + ' / ' + r.ds_dir + ' ns', 'delay spread, omni / horn'], [r.asa + ' deg', 'arrival azimuth spread'], [r.blockage + ' dB', 'person blockage'], [r.rain + ' dB', 'rain over the link'], [r.foliage + ' dB', 'foliage'], ['x' + r.scale, 'delay scale vs ' + r.band + ' GHz set'], [r.ms + ' ms', 'run time'], ['v' + r.version, 'Propagon']]);
  lineChart($('ms-c1'), { xLabel: 'Excess delay (ns)', yLabel: 'Relative power (dB)', unit: 'dB', series: [{ name: 'omnidirectional', x: r.pdp.x, y: r.pdp.y, stems: true }, { name: 'horn on the strongest path', x: r.pdir.x, y: r.pdir.y, scatter: true, color: '#e76624' }] });
  lineChart($('ms-c2'), { xLabel: 'Arrival azimuth relative to the TX bearing (deg)', yLabel: 'Excess delay (ns)', unit: 'ns', series: [{ name: 'paths', x: r.aoa.x, y: r.aoa.y, scatter: true }] });
  lineChart($('ms-c3'), { xLabel: 'Frequency (GHz)', yLabel: 'RMS delay spread (ns)', unit: 'ns', xLog: true, series: [{ name: 'Propagon median', x: r.freq, y: r.ds_med, markers: true }, { name: 'measured mean (FR3 and mmWave campaigns)', x: r.meas_f, y: r.meas_ds, scatter: true, color: '#e76624' }] });
  lineChart($('ms-c4'), { xLabel: 'Distance (m)', yLabel: 'Loss (dB)', unit: 'dB', xLog: true, series: [{ name: 'close-in path loss', x: r.dist, y: r.pl_ci }, { name: 'plus rain, foliage, person', x: r.dist, y: r.pl_total, dash: true, color: '#e76624' }] });
});

let aiLast = null;
runner('ai-run', async () => {
  const use = $('ai-use').value;
  const r = await pgCall('ai_dataset', { use, n_ue: num('ai-n'), seed: num('ai-seed') });
  aiLast = r;
  const k = r.kpis;
  kpi('ai-kpi', [[r.n, 'UEs (samples)'], [k.shape.join(' x '), 'main array'], [r.kpi_metric, r.metric_label], [k.los + ' %', 'line of sight'], [k.indoor + ' %', 'indoor UEs'], [r.mb + ' MB', '.npz file'], [r.ms + ' ms', 'run time'], ['v' + r.version, 'Propagon']]);
  const T = (a, b, c, d) => { $('ai-t1').textContent = a; $('ai-t2').textContent = b; $('ai-t3').textContent = c; $('ai-t4').textContent = d; };
  const C = window.PGCharts.PG_COLORS;
  if (use.startsWith('csi')) {
    T('|H| of the first UE: base-station port vs resource block (dB)', use === 'csi' ? 'Baseline: keep K strongest DFT beams of the eigenvector' : 'Baseline: reuse old CSI (SGCS vs age)', 'Wideband SNR per receive antenna (CDF)', 'UE positions around the centre site (ISD 200 m)');
    heatmap($('ai-c1'), { z: r.c1.z, x: r.c1.x, y: r.c1.y, xLabel: 'Resource block', yLabel: 'Port', unit: 'dB', floor: 30 });
    if (use === 'csi') lineChart($('ai-c2'), { xLabel: 'Beams kept (K of 32)', yLabel: 'Mean SGCS, layer 1', yRange: [0, 1], series: r.c2.series.map(s => ({ name: s.name, x: r.c2.x, y: s.y, markers: true })) });
    else lineChart($('ai-c2'), { xLabel: 'CSI age (ms)', yLabel: 'Mean SGCS, layer 1', yRange: [0, 1], series: r.c2.series.map(s => ({ name: s.name, x: r.c2.x, y: s.y, markers: true })) });
    lineChart($('ai-c3'), { xLabel: 'SNR (dB)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'UEs', x: r.c3.x, y: r.c3.y }] });
  } else if (use.startsWith('beam')) {
    T('L1-RSRP of the 32 base-station beams, first UE, best UE beam (dB)', use === 'beam' ? 'Baseline: best beam among a measured subset (Set B)' : 'Best base-station beam over time (first UEs)', 'Best beam-pair RSRP (CDF)', use === 'beam' ? 'UE positions around the centre site' : 'UE trajectories (first 12)');
    heatmap($('ai-c1'), { z: r.c1.z, x: r.c1.x, y: r.c1.y, xLabel: 'Beam azimuth from sector boresight (deg)', yLabel: 'Beam zenith (deg)', unit: 'dB', floor: 30 });
    if (use === 'beam') lineChart($('ai-c2'), { xLabel: 'Beams measured (Set B size)', yLabel: 'Top-1 (%) and RSRP loss x 10 (dB)', series: r.c2.series.map(s => ({ name: s.name, x: r.c2.x, y: s.y, markers: true })) });
    else lineChart($('ai-c2'), { xLabel: 'Time (ms)', yLabel: 'Best beam index', series: r.c2.series.map((s, i) => ({ name: s.name, x: r.c2.x, y: s.y, markers: true, color: C[i] })) });
    lineChart($('ai-c3'), { xLabel: 'RSRP (dBm)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'UEs', x: r.c3.x, y: r.c3.y }] });
  } else {
    T('Impulse response power of the first UE from the 18 base stations (dB)', 'Nearest base station: impulse response and true time of arrival', 'Weighted-centroid baseline error (CDF)', 'Hall 120 x 60 m: base stations, UEs, baseline estimates');
    heatmap($('ai-c1'), { z: r.c1.z, x: r.c1.x, y: r.c1.y, xLabel: 'Delay (ns)', yLabel: 'Base station', unit: 'dB', floor: 40 });
    lineChart($('ai-c2'), { xLabel: 'Delay (ns)', yLabel: 'Power (dB)', unit: 'dB', series: [{ name: 'CIR, base station ' + r.c2.trp, x: r.c2.x, y: r.c2.y }, { name: 'true LOS time ' + r.c2.toa + ' ns', x: [r.c2.toa, r.c2.toa], y: [-40, 0], dash: true, color: '#e76624' }, { name: 'first path ' + r.c2.fp + ' ns', x: [r.c2.fp, r.c2.fp], y: [-40, 0], dash: true, color: '#5fd3a5' }] });
    lineChart($('ai-c3'), { xLabel: 'Position error (m)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'weighted centroid', x: r.c3.x, y: r.c3.y }] });
    lineChart($('ai-c4'), { xLabel: 'x (m)', yLabel: 'y (m)', series: [{ name: 'base stations', x: r.c4.tx, y: r.c4.ty, scatter: true, color: '#e76624' }, { name: 'UEs', x: r.c4.x, y: r.c4.y, scatter: true }, { name: 'baseline estimates', x: r.c4.ex, y: r.c4.ey, scatter: true, color: '#5fd3a5' }] });
  }
  if (!use.startsWith('pos')) {
    const ser = [{ name: 'UEs', x: r.c4.x, y: r.c4.y, scatter: true }, { name: 'site', x: [0], y: [0], scatter: true, color: '#e76624' }];
    (r.c4.tracks || []).forEach((t, i) => ser.push({ name: i ? '' : 'trajectories', x: t.x, y: t.y, color: '#5fd3a5' }));
    lineChart($('ai-c4'), { xLabel: 'x (m)', yLabel: 'y (m)', series: ser });
  }
  $('ai-sum').textContent = r.summary;
});
$('ai-dl').addEventListener('click', () => {
  if (!aiLast || !aiLast.npz) return;
  const bin = atob(aiLast.npz); const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([u8], { type: 'application/octet-stream' }));
  a.download = 'propagon-' + aiLast.use + '.npz'; a.click(); URL.revokeObjectURL(a.href);
});

runner('dc-run', async () => {
  const r = await pgCall('diff_channel', { off_e: num('dc-e'), off_n: num('dc-n'), bandwidth_mhz: num('dc-bw'), eps_true: num('dc-eps') });
  kpi('dc-kpi', [[r.err + ' m', 'position error'], [r.found.join(', '), 'found (east, north)'], [r.true.join(', '), 'true position'], [r.res_m + ' m', 'delay resolution c / B'], [r.eps_min, 'fitted concrete eps_r (true ' + r.eps_true + ')'], [r.eps_lib, 'library concrete eps_r'], [r.ms + ' ms', 'run time'], ['v' + r.version, 'Propagon']]);
  heatmap($('dc-c1'), { z: r.loss_map, x: r.grid, y: r.grid, xLabel: 'East of the start (m)', yLabel: 'North of the start (m)', unit: '', nullLabel: 'inside a building', points: { x: [0, r.rel_true[0], r.rel_found[0]].concat(r.track.x.filter((_, i) => i % 6 === 0)), y: [0, r.rel_true[1], r.rel_found[1]].concat(r.track.y.filter((_, i) => i % 6 === 0)), name: 'start, true, found, track' }, height: 360 });
  lineChart($('dc-c2'), { xLabel: 'Step', yLabel: 'log10 loss', series: r.hist.map((h, i) => ({ name: 'start ' + (i + 1) + (i === r.best ? ' (kept)' : ''), x: h.map((_, k) => k + 1), y: h })) });
  heatmap($('dc-c3'), { z: [[null, null], [null, null]], x: [-110, 110], y: [-110, 110], xLabel: 'East (m)', yLabel: 'North (m)', unit: '', polys: r.polys, nullLabel: 'street', points: { x: [r.tx[0], r.true[0], r.found[0]].concat(r.rxs.x), y: [r.tx[1], r.true[1], r.found[1]].concat(r.rxs.y), name: 'TX, user, material spots' }, height: 360 });
  lineChart($('dc-c4'), { xLabel: 'Concrete relative permittivity', yLabel: 'log10 loss', series: [{ name: 'channel mismatch at the 4 spots', x: r.sweep, y: r.sweep_loss, markers: true }, { name: 'true ' + r.eps_true, x: [r.eps_true, r.eps_true], y: [Math.min(...r.sweep_loss), Math.max(...r.sweep_loss)], dash: true, color: '#e76624' }] });
});

runner('gc-run', async () => {
  const r = await pgCall('generative', { scenario: $('gc-sc').value, fc_ghz: num('gc-fc'), n: num('gc-n'), seed: num('gc-seed') });
  const unseen = !r.trained.includes(r.fc);
  kpi('gc-kpi', [[r.fc + ' GHz', unseen ? 'carrier not in training' : 'training carrier'], [r.ds.ks, 'KS distance, delay spread'], [r.asa.ks, 'KS, azimuth spread'], [r.coupling_loss.ks, 'KS, coupling loss'], [r.geometry.ks, 'KS, geometry'], [r.ms_model + ' ms', 'model, ' + r.n + ' links'], [r.ms_gen + ' ms', 'generator, same links'], ['v' + r.version, 'Propagon']]);
  const cdf = (id, k, xl, unit) => {
    const ser = [{ name: 'diffusion model', x: r[k].model, y: r.q }, { name: 'TR 38.901 generator', x: r[k].gen, y: r.q, dash: true }];
    if (r[k].gpp) ser.push({ name: '3GPP calibration', x: r[k].gpp, y: r.pct, scatter: true, color: '#e76624' });
    lineChart($(id), { xLabel: xl, yLabel: 'CDF', unit, yRange: [0, 1], series: ser });
  };
  cdf('gc-c1', 'ds', 'Delay spread (ns)', 'ns');
  cdf('gc-c2', 'asa', 'ASA (deg)', 'deg');
  cdf('gc-c3', 'coupling_loss', 'Coupling loss (dB)', 'dB');
  const L = r.link;
  lineChart($('gc-c4'), { xLabel: 'Distance (m)', yLabel: 'Loss (dB)', unit: 'dB', xLog: true, series: [{ name: 'LOS samples', x: L.LOS.d, y: L.LOS.loss, scatter: true }, { name: 'NLOS samples', x: L.NLOS.d, y: L.NLOS.loss, scatter: true, color: '#e76624' }, { name: 'LOS path loss (38.901)', x: L.LOS.dl, y: L.LOS.pl, color: '#5fd3a5' }, { name: 'NLOS path loss (38.901)', x: L.NLOS.dl, y: L.NLOS.pl, dash: true, color: '#ffffff' }] });
});

runner('nm-run', async () => {
  const cmp = $('nm-cmp').value === '1';
  const r = await pgCall('neural_map', { city_seed: num('nm-city'), layout: $('nm-lay').value, tx_kind: $('nm-tx').value, compare: cmp, seed: num('nm-seed') });
  const k = [[r.ms_net + ' ms', 'network, 64 x 64 map']];
  if (cmp) k.push([r.ms_rt + ' ms', 'ray tracer, same map'], [r.rmse_los + ' dB', 'RMSE, line of sight'], [r.med_nlos + ' dB', 'median error, NLOS'], [r.rmse_nlos + ' dB', 'RMSE, NLOS'], [Math.round(100 * r.nopath_share) + ' %', 'cells with no traced path'], [r.nopath_found === null ? 'none' : Math.round(100 * r.nopath_found) + ' %', 'of those flagged by the network']);
  k.push([r.n_buildings, 'buildings'], ['v' + r.version, 'Propagon']);
  kpi('nm-kpi', k);
  const pts = { x: [r.tx[0]], y: [r.tx[1]], name: 'transmitter' };
  const hm = (id, z, unit, extra) => heatmap($(id), Object.assign({ z, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', unit, polys: r.polys, nullLabel: 'inside a building or no path', points: pts, height: 380 }, extra || {}));
  const mx = Math.max(...[].concat(...r.g_nn).filter(v => v !== null), ...(cmp ? [].concat(...r.g_rt).filter(v => v !== null) : []));
  const scale = { hi: Math.ceil(mx), lo: -150 };
  hm('nm-c1', r.g_nn, 'dB', scale);
  if (!cmp) { ['nm-c2', 'nm-c3', 'nm-c4'].forEach(id => { $(id).innerHTML = '<p style="color:var(--mute)">Turn on "compare with the ray tracer" to trace the same map.</p>'; }); return; }
  hm('nm-c2', r.g_rt, 'dB', scale);
  hm('nm-c3', r.err, 'dB', { nullLabel: 'inside a building or no traced path', hi: 30, lo: -30 });
  const S = r.scatter, L = i => S.los[i], N = i => !S.los[i];
  const sub = (a, f) => a.filter((_, i) => f(i));
  lineChart($('nm-c4'), { xLabel: 'Distance from the transmitter (m)', yLabel: 'Path gain (dB)', unit: 'dB', series: [
    { name: 'ray tracer, NLOS', x: sub(S.d, N), y: sub(S.rt, N), scatter: true, color: '#e76624' },
    { name: 'network, NLOS', x: sub(S.d, N), y: sub(S.nn, N), scatter: true, color: '#ffffff' },
    { name: 'ray tracer, LOS', x: sub(S.d, L), y: sub(S.rt, L), scatter: true, color: '#5fd3a5' },
    { name: 'network, LOS', x: sub(S.d, L), y: sub(S.nn, L), scatter: true, color: '#9fc5ff' }] });
});

let lcData = null;
async function lcLoad() {                    // the campus data (0.5 MB) is fetched on the first run only
  const py = await window.propagonRuntime();
  if (!lcData) {
    lcData = (async () => {
      const txt = await window.propagonFile('data/powder_twin.json');
      py.FS.mkdirTree('/home/pyodide/data');
      py.FS.writeFile('/home/pyodide/data/powder_twin.json', txt);
    })();
    lcData.catch(() => { lcData = null; });
  }
  return lcData;
}
runner('lc-run', async () => {
  await lcLoad();
  const r = await pgCall('learned_calibration', { n_links: num('lc-n'), site: $('lc-site').value, noise_floor: $('lc-floor').value === '1', prior_factor: num('lc-prior'), seed: num('lc-seed') });
  const g = r.glass, blue = '#338ced', orange = '#e76624', green = '#5fd3a5', grey = '#9aa3ae';
  kpi('lc-kpi', [[r.rmse + ' dB', 'RMS error, test links'], [r.rmse_ls + ' dB', 'least squares, same links'], [r.cover + ' %', 'test links in the 90 % interval'], [r.n_train, 'links used'], [r.n_below, 'of them below the noise floor'], [r.n_test.toLocaleString('en-US'), 'test links'], [g.eps + ' (' + g.lo + ' to ' + g.hi + ')', 'glass permittivity, 90 % interval'], [r.ok && g.ok ? 'converged' : 'not converged', 'sampler check' + (r.ok && g.ok ? '' : ': do not trust the intervals, try another seed')], ['v' + r.version, 'Propagon']]);
  const area = (x, lo, hi, color, name) => ({ x: x.concat([...x].reverse()), y: hi.concat([...lo].reverse()), color, name });
  const C = r.curve;
  lineChart($('lc-c1'), { xLabel: 'Distance (m)', yLabel: 'Received power (dBm)', unit: 'dBm', xLog: true, areas: [area(C.d, C.low, C.high, blue, '90 % interval')], series: [
    { name: 'test links', x: r.test.d, y: r.test.y, scatter: true, color: grey }, { name: 'fitted links', x: r.train.d, y: r.train.y, scatter: true, color: orange },
    { name: 'prediction', x: C.d, y: C.mean, color: blue }, { name: 'noise floor', x: [C.d[0], C.d[C.d.length - 1]], y: [C.floor, C.floor], dash: true, color: '#ffffff' }] });
  const E = [...r.exponents].sort((a, b) => a.m - b.m), ix = E.map((_, i) => i + 1);
  lineChart($('lc-c2'), { xLabel: 'Receiver, sorted', yLabel: 'Path-loss exponent', areas: [area(ix, E.map(e => e.lo), E.map(e => e.hi), blue, '90 % interval')], series: [
    { name: 'median', x: ix, y: E.map(e => e.m), color: blue }, { name: 'new receiver', x: [1, ix.length], y: [r.new[0], r.new[0]], dash: true, color: grey },
    { name: 'shown on the left', x: [E.findIndex(e => e.site === r.site) + 1], y: [E.find(e => e.site === r.site).m], scatter: true, color: orange }] });
  lineChart($('lc-c3'), { xLabel: 'Relative permittivity of the glass at 234 GHz', yLabel: 'Probability density', series: [
    { name: 'before (prior)', x: g.x, y: g.prior, color: grey, dash: true }, { name: 'after the data', x: g.x, y: g.post, color: green }, { name: 'ITU-R P.2040', x: [g.itu, g.itu], y: [0, Math.max(...g.post)], color: orange }] });
  const cs = [blue, orange];
  lineChart($('lc-c4'), { xLabel: 'Angle from the wall normal (degrees)', yLabel: 'Reflection loss (dB)', unit: 'dB', areas: g.bands.map((b, i) => area(g.a, b.low, b.high, cs[i], b.ghz + ' GHz')),
    series: g.bands.flatMap((b, i) => [{ name: b.ghz + ' GHz fit', x: g.a, y: b.mean, color: cs[i] }, { name: b.ghz + ' GHz data', x: b.inc, y: b.loss, scatter: true, color: cs[i] }]) });
});

runner('cs-run', async () => {
  const task = $('cs-task').value;
  const r = await pgCall('csi_ai', { task, n_ue: num('cs-n'), speed_kmh: Number($('cs-sp').value), seed: num('cs-seed') });
  const f3 = v => (v >= 0 ? '+' : '') + v.toFixed(3);
  if (task === 'compression') {
    const k = r.ai.map(a => [a.sgcs.toFixed(3), 'AI, ' + a.bits + ' bits (codebook ' + a.etype2_same_payload.toFixed(3) + ')']);
    kpi('cs-kpi', k.concat([[r.n, 'users'], [(r.ms / 1000).toFixed(1) + ' s', 'run time'], ['v' + r.version, 'Propagon']]));
    $('cs-t1').textContent = 'SGCS against payload: codebook, AI models and the companies of TR 38.843';
    $('cs-t2').textContent = 'SGCS of each user (CDF), AI model against the codebook at the same payload';
    const ser = [{ name: 'enhanced Type II codebook', x: r.etype2.map(e => e.bits), y: r.etype2.map(e => e.sgcs), markers: true },
      { name: 'AI models', x: r.ai.map(a => a.bits), y: r.ai.map(a => a.sgcs), markers: true, color: '#e76624' }];
    const mid = { X: 60, Y: 120, Z: 240 };
    ['X', 'Y', 'Z'].forEach(kk => { const c = r.companies[kk]; if (c.bench) ser.push({ name: 'companies ' + kk, x: [mid[kk], mid[kk]], y: [c.bench.p10, c.bench.p90], color: '#888888' }); });
    lineChart($('cs-c1'), { xLabel: 'Payload (bits)', yLabel: 'Mean SGCS', series: ser });
    const cs = [];
    ['X', 'Z'].forEach((kk, i) => { const c = r.cdf[kk]; cs.push({ name: 'AI ' + c.ai_bits + ' bits', x: c.ai, y: r.q, color: i ? '#5fd3a5' : '#e76624' }, { name: 'codebook ' + c.et_bits + ' bits', x: c.et, y: r.q, dash: true, color: i ? '#5fd3a5' : '#e76624' }); });
    lineChart($('cs-c2'), { xLabel: 'SGCS', yLabel: 'CDF', yRange: [0, 1], series: cs });
  } else {
    const c = r.companies || {};
    kpi('cs-kpi', [[r.r.nearest.sgcs.toFixed(3), 'nearest historical CSI'], [r.r.wiener.sgcs.toFixed(3), 'Wiener filter'], [r.r.ai.sgcs.toFixed(3), 'AI predictor'], [f3(r.r.ai.sgcs - r.r.nearest.sgcs), 'AI gain over the last report'],
      [c.companies_gain ? f3(c.companies_gain.median) : 'n/a', 'companies, median gain'], [r.r.ai.nmse_db.toFixed(1) + ' dB', 'AI channel NMSE'], [(r.ms / 1000).toFixed(1) + ' s', 'run time'], ['v' + r.version, 'Propagon']]);
    $('cs-t1').textContent = 'SGCS 5 ms ahead: Propagon and the companies of TR 38.843 at ' + r.speed + ' km/h';
    $('cs-t2').textContent = 'One channel coefficient over time (real part): true, last report, Wiener, AI';
    const ser = [{ name: 'Propagon', x: [1, 2, 3], y: [r.r.nearest.sgcs, r.r.wiener.sgcs, r.r.ai.sgcs], scatter: true, color: '#e76624' }];
    if (c.companies_benchmark1) ser.push({ name: 'companies', x: [1.1, 1.1], y: [c.companies_benchmark1.p10, c.companies_benchmark1.p90], color: '#888888' });
    if (c.companies_benchmark2) ser.push({ name: 'companies ', x: [2.1, 2.1], y: [c.companies_benchmark2.p10, c.companies_benchmark2.p90], color: '#888888' });
    lineChart($('cs-c1'), { xLabel: '1 = last report, 2 = Wiener, 3 = AI', yLabel: 'Mean SGCS', series: ser });
    const T = r.trace;
    lineChart($('cs-c2'), { xLabel: 'Time (ms)', yLabel: 'Re h / max |h|', series: [{ name: 'true', x: T.t, y: T.true_re }, { name: 'last report', x: T.t, y: T.nearest_re, dash: true, color: '#888888' }, { name: 'Wiener', x: T.t, y: T.wiener_re, dash: true, color: '#5fd3a5' }, { name: 'AI', x: T.t, y: T.ai_re, color: '#e76624' }] });
  }
});

const mhEsc = t => String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const mhNum = v => typeof v === 'number' ? (Math.abs(v) >= 1e4 ? v.toLocaleString('en-US') : Number(v.toPrecision(3)).toString()) : mhEsc(v);
const mhList = (title, o) => { const k = Object.keys(o || {}); return k.length ? `<p class="mh-h">${title}</p><ul>` + k.map(x => `<li><b>${mhEsc(x)}:</b> ${Array.isArray(o[x]) ? o[x].map(mhNum).join(', ') : mhNum(o[x])}</li>`).join('') + '</ul>' : ''; };
async function mhWeights(id) {           // receiver weights are fetched on first use, as on the Link page
  const m = /^neural-receiver-(.*)$/.exec(id);
  if (!m) return;
  const py = await window.propagonRuntime(), f = `propagon/link/data/neural_rx_${m[1]}.json`, path = '/home/pyodide/' + f;
  if (py.FS.analyzePath(path).exists) return;
  py.FS.writeFile(path, await window.propagonFile(f));
}
runner('mh-run', async () => {
  const id = $('mh-id').value;
  await mhWeights(id);
  const r = await pgCall('model_hub', { model_id: id });
  const c = r.card;
  kpi('mh-kpi', [[r.value.toFixed(4), 'check, rerun here'], [r.expected.toFixed(4), 'value on the card'], [r.ok ? 'match' : 'different', 'result'], [r.hash_ok ? 'ok' : 'changed', 'SHA-256 of the weights'],
    [c.parameters.toLocaleString('en-US'), 'weights'], [(c.size_bytes / 1e3).toFixed(0) + ' kB', 'file'], [(r.ms_check / 1000).toFixed(1) + ' s', 'check time'], ['v' + r.version, 'Propagon']]);
  const ms = c.metrics.filter(m => typeof m.value === 'number');
  const ser = [{ name: 'model', x: ms.map((_, i) => i + 1), y: ms.map(m => m.value), scatter: true, color: '#e76624' }];
  const ref = ms.map((m, i) => [i + 1, m.reference]).filter(p => typeof p[1] === 'number');
  if (ref.length) ser.push({ name: 'reference', x: ref.map(p => p[0]), y: ref.map(p => p[1]), scatter: true, color: '#9aa3ae' });
  $('mh-t1').textContent = 'Accuracy on unseen data: ' + ms.map((m, i) => (i + 1) + ' = ' + m.name + (m.unit ? ' (' + m.unit + ')' : '') + (m.reference_name ? ', reference: ' + m.reference_name : '')).join('; ');
  lineChart($('mh-c1'), { xLabel: 'Metric (see the title)', yLabel: 'Value', series: ser });
  $('mh-card').innerHTML = `<p><b>${mhEsc(c.name)}</b> <code>${mhEsc(c.id)}</code>, since ${mhEsc(c.introduced)}</p><p>${mhEsc(c.summary)}</p>`
    + mhList('Training data', c.training) + mhList('Valid range', c.valid)
    + '<p class="mh-h">Limits</p><ul>' + c.limits.map(x => `<li>${mhEsc(x)}</li>`).join('') + '</ul>'
    + `<p class="mh-h">Check</p><p>${mhEsc(c.check.what)}. Load it with <code>hub.load("${mhEsc(c.id)}")</code>.</p><p class="mh-sha">SHA-256 ${mhEsc(c.sha256)}</p>`;
});

runner('gp-run', async () => {
  const r = await pgCall('gpu', { bandwidth_mhz: num('gp-bw'), n_sc: num('gp-n'), rows: num('gp-r'), cols: num('gp-c'), precision: $('gp-p').value, seed: num('gp-seed') });
  kpi('gp-kpi', [[r.shape.join(' x '), 'H (time, freq, rx, tx)'], [r.t_einsum + ' ms', 'plain einsum formula'], [r.t_sel + ' ms', 'Propagon engine, ' + r.precision], [r.speedup + 'x', 'speed-up on this CPU'], [r.sel_err, 'max rel. error, ' + r.precision], ['v' + r.version, 'Propagon']]);
  heatmap($('gp-c1'), { z: r.mag, x: r.f, y: r.t, xLabel: 'Subcarrier offset (MHz)', yLabel: 'Time (s)', unit: 'dB', floor: 40 });
  lineChart($('gp-c2'), { xLabel: 'Subcarrier offset (MHz)', yLabel: 'Mean power (dB)', unit: 'dB', series: r.port.map((y, i) => ({ name: 'BS port ' + i, x: r.f, y })) });
  lineChart($('gp-c3'), { xLabel: 'Subcarrier offset (MHz)', yLabel: 'log10 relative error', series: [{ name: r.precision + ' vs einsum (double)', x: r.f, y: r.err }] });
  lineChart($('gp-c4'), { xLabel: 'Eigen-mode', yLabel: 'Singular value (dB, normalised)', unit: 'dB', series: [{ name: 'centre subcarrier, t = 0', x: r.sv.map((_, i) => i + 1), y: r.sv }] });
});

runner('is-run', async () => {
  const r = await pgCall('isac', { scenario: $('is-sc').value, target: $('is-tg').value, mode: $('is-mode').value, speed: num('is-v'), wall: $('is-wall').value === '1', seed: num('is-seed') });
  kpi('is-kpi', [[r.range_m + ' m', r.mode === 'TRP-UE' ? 'bistatic range' : 'target range'], [r.doppler_hz + ' Hz', 'target Doppler'], [r.target_db + ' dB', 'target channel gain'], [r.background_db + ' dB', 'background gain'], [r.los ? 'LOS' : 'NLOS', 'sensor to target'], ['v' + r.version, 'Propagon']]);
  heatmap($('is-c1'), { z: r.rd, x: r.dop, y: r.rng, xLabel: 'Doppler (Hz)', yLabel: r.mode === 'TRP-UE' ? 'Bistatic range (m)' : 'Range (m)', unit: 'dB', floor: 60 });
  lineChart($('is-c2'), { xLabel: r.mode === 'TRP-UE' ? 'Bistatic range (m)' : 'Range (m)', yLabel: 'Power (dB)', unit: 'dB', series: [{ name: 'target', x: r.edges, y: r.prof.target }, { name: 'background', x: r.edges, y: r.prof.background }] });
  lineChart($('is-c3'), { xLabel: 'Aspect angle (deg, 0 = front)', yLabel: 'RCS (dBsm)', unit: 'dBsm', series: [{ name: 'sigma_M sigma_D', x: r.az, y: r.rcs }] });
  lineChart($('is-c4'), { xLabel: 'Coupling gain (dB), ' + r.case + ' ' + r.cal_fc + ' GHz', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'target, Propagon', x: r.cal_t, y: r.cal_q }, { name: 'target, 3GPP', x: r.ref_t, y: r.cal_q, dash: true }, { name: 'background, Propagon', x: r.cal_b, y: r.cal_q }, { name: 'background, 3GPP', x: r.ref_b, y: r.cal_q, dash: true }] });
});

runner('tb-run', async () => {
  const r = await pgCall('tables', { family: $('tb-fam').value, fc_ghz: num('tb-fc'), ds_shift: num('tb-ds'), sf_sigma: num('tb-sf'), pl_offset: num('tb-pl'), pl_model: $('tb-plm').value, n_links: num('tb-n'), seed: num('tb-seed') });
  const b = r.cdf.bundled, e = r.cdf.edited;
  kpi('tb-kpi', [[b.ds_med + ' → ' + e.ds_med + ' ns', 'median delay spread'], [b.loss_med + ' → ' + e.loss_med + ' dB', 'median coupling loss'], [r.n_keys, 'parameters in the table'], [r.pl_model, 'NLOS path-loss model'], ['v' + r.version, 'Propagon']]);
  lineChart($('tb-c1'), { xLabel: 'Distance (m)', yLabel: 'Path loss (dB)', unit: 'dB', xLog: true, series: [{ name: 'LOS', x: r.d, y: r.pl.bundled_los }, { name: 'NLOS, bundled', x: r.d, y: r.pl.bundled_nlos }, { name: 'NLOS, edited', x: r.d, y: r.pl.edited_nlos }, { name: 'free space', x: r.d, y: r.fspl, dash: true }] });
  lineChart($('tb-c2'), { xLabel: 'Delay spread (ns)', xLog: true, yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'bundled table', x: b.ds, y: r.q }, { name: 'edited table', x: e.ds, y: r.q }] });
  lineChart($('tb-c3'), { xLabel: 'Coupling loss (dB)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'bundled table', x: b.loss, y: r.q }, { name: 'edited table', x: e.loss, y: r.q }] });
  const ser = [], C = window.PGCharts.PG_COLORS;
  r.drift.enhanced.forEach((y, i) => ser.push({ name: 'path ' + (i + 1) + ', enhanced', x: r.s, y, color: C[i] }));
  r.drift.baseline.forEach((y, i) => ser.push({ name: 'path ' + (i + 1) + ', baseline', x: r.s, y, dash: true, color: C[i] }));
  lineChart($('tb-c4'), { xLabel: 'Distance walked (m)', yLabel: 'Delay (ns, LOS = 0)', series: ser });
  $('tb-conf').textContent = r.conf;
});

runner('sc-run', async () => {
  const r = await pgCall('consistency', { acf: $('sc-acf').value, scenario: $('sc-sc').value, fc_ghz: num('sc-fc'), walk: num('sc-w'), step: num('sc-st'), seed: num('sc-seed') });
  const jump = a => { let s = 0, n = 0; a.forEach(y => { for (let i = 1; i < y.length; i++) if (isFinite(y[i]) && isFinite(y[i - 1])) { s += Math.abs(y[i] - y[i - 1]); n++; } }); return n ? (s / n).toFixed(1) : '0'; };
  kpi('sc-kpi', [[jump(r.independent.slice(1)) + ' ns', 'mean step change, independent'], [jump(r.consistent.slice(1)) + ' ns', 'mean step change, consistent'], [r.corr + ' m', 'NLOS correlation distance (Table 7.6.3.1-2)'], ['v' + r.version, 'Propagon']]);
  const ser = arr => arr.slice(1, 4).map((y, i) => ({ name: 'cluster ' + (i + 2), x: r.x, y }));
  const all = r.independent.slice(1, 4).concat(r.consistent.slice(1, 4)).flat().filter(v => isFinite(v));
  const yr = [0, Math.max(...all) * 1.05];
  lineChart($('sc-c1'), { xLabel: 'Position along the street (m)', yLabel: 'Excess delay (ns)', yRange: yr, series: ser(r.independent) });
  lineChart($('sc-c2'), { xLabel: 'Position along the street (m)', yLabel: 'Excess delay (ns)', yRange: yr, series: ser(r.consistent) });
  lineChart($('sc-c3'), { xLabel: 'Distance (m), decorrelation distance 10 m', yLabel: 'Correlation', series: [{ name: 'target', x: r.acf.d, y: r.acf.target }, { name: 'this realisation', x: r.acf.d, y: r.acf.realised, dash: true }, { name: 'estimated from samples', x: r.acf.est_d, y: r.acf.est }] });
  heatmap($('sc-c4'), { z: r.map.z, x: r.map.x, y: r.map.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: '', height: 380 });
});

runner('gr-run', async () => {
  const r = await pgCall('ground', { ground: $('gr-g').value, fc_ghz: num('gr-fc'), h_tx: num('gr-ht'), h_rx: num('gr-hr'), scenario: $('gr-sc').value, seed: num('gr-seed') });
  const eps = r.eps[0] + (r.eps[1] < 0 ? ' − j' : ' + j') + Math.abs(r.eps[1]);
  kpi('gr-kpi', [[eps, 'ground permittivity'], [r.brewster + '°', 'Brewster angle (grazing)'], [(r.breakpoint / 1000).toFixed(r.breakpoint < 1e4 ? 2 : 0) + ' km', 'two-ray breakpoint 4 h_BS h_UE / λ'], ['v' + r.version, 'Propagon']]);
  lineChart($('gr-c1'), { xLabel: 'Distance (m)', yLabel: 'Relative to free space (dB)', xLog: true, series: [{ name: 'vertical (V-V)', x: r.d, y: r.vv }, { name: 'horizontal (H-H)', x: r.d, y: r.hh }] });
  lineChart($('gr-c2'), { xLabel: 'Grazing angle (deg)', yLabel: '|R|', series: [{ name: 'parallel (vertical)', x: r.grazing, y: r.r_par }, { name: 'perpendicular (horizontal)', x: r.grazing, y: r.r_per }] });
  lineChart($('gr-c3'), { xLabel: 'Cluster delay (ns)', yLabel: 'Cluster power (dB)', series: r.pdp.map(p => ({ name: p.f + ' GHz', x: p.t, y: p.p, markers: true })) });
  lineChart($('gr-c4'), { xLabel: 'Carrier (GHz)', yLabel: 'Delay spread (ns)', series: [{ name: 'target (LSP)', x: r.pdp.map(p => p.f), y: r.pdp.map(p => p.ds_target), markers: true }, { name: 'realised from clusters', x: r.pdp.map(p => p.f), y: r.pdp.map(p => p.ds), dash: true, markers: true }] });
});

let tb2Xml = '';
runner('tb2-run', async () => {
  const r = await pgCall('toolbox', { kind: $('tb2-k').value, hpbw_az: num('tb2-az'), hpbw_el: num('tb2-el'), rear_db: num('tb2-rear'), tilt: num('tb2-tilt'), M: num('tb2-m'), N: num('tb2-n'), steer_az: num('tb2-st') });
  kpi('tb2-kpi', [[r.directivity + ' dBi', 'directivity'], [r.hpbw_az + '° / ' + r.hpbw_el + '°', 'half-power width, az / el'], [r.pointing[0].toFixed(0) + '°, ' + r.pointing[1].toFixed(0) + '°', 'beam direction, az / el'], [r.elements + ' / ' + r.ports, 'elements / ports'], ['v' + r.version, 'Propagon']]);
  lineChart($('tb2-c1'), { xLabel: 'Azimuth (deg)', yLabel: 'Gain (dBi)', series: [{ name: 'gain', x: r.az, y: r.cut_az }] });
  lineChart($('tb2-c2'), { xLabel: 'Elevation (deg)', yLabel: 'Gain (dBi)', series: [{ name: 'gain', x: r.el, y: r.cut_el }] });
  heatmap($('tb2-c3'), { z: r.map.z, x: r.map.x, y: r.map.y, xLabel: 'Azimuth (deg)', yLabel: 'Elevation (deg)', unit: 'dBi' });
  tb2Xml = r.qdant;
  $('tb2-xml').textContent = r.qdant.replace(/></g, '>\n<');
});
$('tb2-dl').addEventListener('click', () => {
  if (!tb2Xml) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([tb2Xml], { type: 'application/xml' }));
  a.download = 'propagon-element.qdant'; a.click(); URL.revokeObjectURL(a.href);
});
runner('ll-run', async () => {
  const r = await pgCall('linklevel', { model: $('ll-m').value, ds_ns: num('ll-ds'), asa: num('ll-asa'), k_db: num('ll-k'), beam_deg: num('ll-bw'), bs: $('ll-bs').value, speed_kmh: num('ll-v'), fc_ghz: num('ll-fc'), seed: num('ll-seed') });
  kpi('ll-kpi', [[r.ds_ns + ' ns', 'delay spread'], [r.k == null ? 'NLOS' : r.k + ' dB', 'K-factor'], [r.asa_model + '° → ' + r.asa + '°', 'AOA spread'], [r.s == null ? '-' : r.s, 'scale factor s'], [r.tdl.n + ' taps, ' + r.tdl.ds + ' ns', 'beamformed TDL'], ['v' + r.version, 'Propagon']]);
  const lo = Math.min(...r.pdp.p, ...r.tdl.p) - 3;
  lineChart($('ll-c1'), { xLabel: 'Delay (ns)', yLabel: 'Power (dB)', yRange: [lo, 1], series: [{ name: r.name, x: r.pdp.d, y: r.pdp.p, stems: true }, { name: 'Beamformed TDL', x: r.tdl.d, y: r.tdl.p, stems: true }] });
  const lo2 = Math.min(...r.aoa.p_model, ...r.aoa.p) - 3;
  lineChart($('ll-c2'), { xLabel: 'AOA (deg)', yLabel: 'Power (dB)', xRange: [-180, 180], yRange: [lo2, 1], series: [{ name: 'Tabulated', x: r.aoa.model, y: r.aoa.p_model, stems: true }, { name: 'Scaled', x: r.aoa.scaled, y: r.aoa.p, stems: true }] });
  lineChart($('ll-c3'), { xLabel: 'Frequency offset (MHz)', yLabel: 'Gain (dB)', unit: 'dB', series: r.H.map((h, i) => ({ name: 't = ' + r.t[i] + ' ms', x: r.f, y: h })) });
});

runner('nw-run', async () => {
  const r = await pgCall('network', { isd: num('nw-isd'), n_sites: num('nw-n'), scenario: $('nw-sc').value, fc_ghz: num('nw-fc'), tilt: num('nw-tilt'), kind: $('nw-kind').value, drive: num('nw-d'), seed: num('nw-seed') });
  const nl = r.segs.filter(s => s.state === 'NLOS').length;
  kpi('nw-kpi', [[r.n_tx, 'sectors'], [r.segs.length, 'segments on the drive'], [nl, 'NLOS segments'], [r.serving, 'serving sector'], ['v' + r.version, 'Propagon']]);
  heatmap($('nw-c1'), { z: r.best, x: r.x, y: r.x, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dBm', polys: [[r.drive.x, r.drive.y]], points: { x: r.sites.x, y: r.sites.y, name: 'sites' }, height: 420 });
  const st = r.s.map(v => { let k = 0; r.segs.forEach((g, i) => { if (v >= g.start) k = i; }); return r.segs[k].state; });
  const ser = ['LOS', 'NLOS'].map(S => ({ name: S + ' segments', x: r.s, y: r.p.map((v, i) => st[i] === S ? v : NaN) }));
  lineChart($('nw-c2'), { xLabel: 'Distance driven (m)', yLabel: 'Received power (dBm)', series: ser });
  $('nw-seg').textContent = 'Segments: ' + r.segs.map(g => g.start + ' m ' + g.scenario + ' ' + g.state).join(' · ');
});

runner('sa-run', async () => {
  const r = await pgCall('satellites', { constellation: $('sa-c').value, lat: num('sa-lat'), lon: num('sa-lon'), min_el: num('sa-el'), minutes: num('sa-min'), fc_ghz: num('sa-fc'), case: Number($('sa-case').value) });
  kpi('sa-kpi', [[r.n_sat, 'satellites, ' + r.altitude_km + ' km'], [r.period_min + ' min', 'orbit period'], [r.visible, 'above the mask in the window'], [r.coverage + ' %', 'time with a satellite'], [r.handovers, 'handovers'], ['±' + r.max_fd + ' kHz', 'max Doppler, serving'], ['v' + r.version, 'Propagon']]);
  const nan = a => a.map(v => v === null ? NaN : v);
  // all visible satellites as one series (gaps between passes), the serving one on top
  const sx = [], sy = [];
  r.el.forEach(e => { sx.push(...r.t, r.t[r.t.length - 1]); sy.push(...nan(e.y), NaN); });
  const ser = [{ name: r.el.length + ' visible satellites', x: sx, y: sy },
               { name: 'serving', x: r.t, y: nan(r.serv_el), color: '#ffffff' }];
  lineChart($('sa-c1'), { xLabel: 'Time (min)', yLabel: 'Elevation (deg)', yRange: [0, 90], series: ser });
  lineChart($('sa-c2'), { xLabel: 'Time (min)', yLabel: 'Doppler (kHz)', series: [{ name: 'serving', x: r.t, y: nan(r.serv_fd) }] });
  const cdf = (id, m, lab) => lineChart($(id), { xLabel: lab, yLabel: 'CDF', yRange: [0, 1], series: [
    { name: 'Propagon', x: r.cdf[m].x, y: r.cdf[m].y },
    { name: '3GPP avg.', x: r.cdf[m].ref, y: [0.05, 0.5, 0.95], markers: true, dash: '2 4' }] });
  cdf('sa-c3', 'coupling_loss', 'Coupling loss (dB), case ' + r.case.n);
  cdf('sa-c4', 'sinr', 'Geometry SINR (dB), case ' + r.case.n);
});

runner('re-run', async () => {
  const r = await pgCall('gpu_raytrace', { blocks: num('re-b'), sites: num('re-s'), res: num('re-n'), max_depth: num('re-d'), diffraction: $('re-f').value === '1', compare: $('re-k').value === '1' });
  const k = [[r.triangles, 'triangles in the city'], [r.n_rx, 'outdoor locations'], [r.ms_bvh + ' ms', '2.4 engine, one site']];
  if (r.ms_brute != null) k.push([r.ms_brute + ' ms', '2.3 engine, same site'], [(r.ms_brute / Math.max(1, r.ms_bvh)).toFixed(1) + 'x', 'faster'], [r.same_paths ? 'identical' : 'differ', 'paths, max gain diff ' + r.max_diff_db + ' dB']);
  k.push([r.ms_many + ' ms', r.n_sites + ' sites in one trace_many'], [r.paths, 'paths in total'], [r.median_db + ' dB', 'median best-server gain'], ['v' + r.version, 'Propagon']);
  kpi('re-kpi', k);
  const pal = [[51, 140, 237], [251, 179, 21], [95, 211, 165], [255, 107, 107], [155, 140, 255], [231, 102, 36]].slice(0, r.n_sites);
  const pts = { x: r.tx.map(t => t[0]), y: r.tx.map(t => t[1]), name: 'base stations (25 m masts)' };
  heatmap($('re-c1'), { z: r.server, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', lo: 1, hi: r.n_sites, palette: pal, categories: r.tx.map((_, i) => 'site ' + (i + 1) + ' (' + r.per_site[i] + ')'), polys: r.polys, nullLabel: 'inside a building or no path', points: pts, height: 400 });
  heatmap($('re-c2'), { z: r.gain, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', polys: r.polys, nullLabel: 'inside a building or no path', points: pts, height: 400 });
  if (r.pair) {
    const lo = Math.min(...r.pair.old), hi = Math.max(...r.pair.old);
    lineChart($('re-c3'), { xLabel: '2.3 engine (dB)', yLabel: '2.4 engine (dB)', unit: 'dB', series: [{ name: 'one location', x: r.pair.old, y: r.pair.new, scatter: true }, { name: 'equal', x: [lo, hi], y: [lo, hi], dash: true, color: '#e76624' }] });
  } else $('re-c3').innerHTML = '<p class="note">Set "Compare with 2.3" to yes to trace the first site with both engines.</p>';
  if (r.cdf) lineChart($('re-c4'), { xLabel: 'Best-server path gain (dB)', yLabel: 'CDF', unit: 'dB', yRange: [0, 1], series: [{ name: r.n_sites + ' sites', x: r.cdf.g, y: r.cdf.q }] });
});

runner('ip-run', async () => {
  const r = await pgCall('interaction_physics', { refraction: $('ip-r').value === '1', mixed: $('ip-m').value === '1', scattering: $('ip-s').value === '1', pattern: $('ip-p').value, alpha_r: num('ip-ar'), alpha_i: num('ip-ai'), lambda_: num('ip-l'), xpd: num('ip-x'), res: num('ip-n') });
  const k = [[r.base_cov + ' %', 'outdoor coverage, 2.4'], [r.new_cov + ' %', 'outdoor coverage, 2.5'], [r.base_med + ' → ' + r.new_med + ' dB', 'median outdoor gain']];
  if (r.indoor_cov != null) k.push([r.indoor_cov + ' %', 'indoor points with a path']);
  k.push([r.n_mixed, 'mixed paths'], [r.n_trans, 'through-wall paths'], [r.ms_base + ' / ' + r.ms_new + ' ms', '2.4 / 2.5 trace time'], ['v' + r.version, 'Propagon']);
  kpi('ip-kpi', k);
  const pts = { x: [r.tx[0]], y: [r.tx[1]], name: 'base station (20 m)' };
  const all = [...r.g_base.flat(), ...r.g_new.flat()].filter(v => v != null);
  const lo = Math.max(Math.min(...all), -160), hi = Math.max(...all);
  const hm = (id, z) => heatmap($(id), { z, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', lo, hi, polys: r.polys, nullLabel: 'no path (or indoor)', points: pts, height: 380 });
  hm('ip-c1', r.g_base); hm('ip-c2', r.g_new);
  const rows = Object.entries(r.share).map(([n, v]) => {
    const w = Math.max(0.5, Math.min(100, v));
    return '<div style="display:flex;align-items:center;gap:10px;margin:6px 0"><span style="width:190px;font-size:13px">' + n + '</span><span style="flex:1;background:rgba(255,255,255,.08);height:14px"><span style="display:block;height:14px;width:' + (v > 0 ? w : 0) + '%;background:#338ced"></span></span><span style="width:110px;text-align:right;font-size:13px">' + v.toFixed(2) + ' % (' + r.counts[n] + ')</span></div>';
  });
  $('ip-c3').innerHTML = rows.join('') + '<p class="note">Percent of the total received power over all locations, with the number of paths in brackets.</p>';
  lineChart($('ip-c4'), { xLabel: 'Scattered direction from the normal (deg), specular at +45', yLabel: 'Pattern f (1/sr)', series: [{ name: $('ip-p').selectedOptions[0].text, x: r.cut.theta, y: r.cut.f }, { name: 'Lambertian', x: r.cut.theta, y: r.cut.lam, dash: true, color: '#e76624' }] });
});

runner('mv-run', async () => {
  const r = await pgCall('moving_scene', { vehicles: num('mv-n'), speed_kmh: num('mv-v'), user_kmh: num('mv-u'), fc_ghz: Number($('mv-f').value), duration_ms: num('mv-t'), mixed: $('mv-m').value === '1', seed: num('mv-s') });
  kpi('mv-kpi', [[r.n_vehicles, 'vehicles'], [r.n_paths, 'paths'], [r.n_vehicle_paths, 'paths off a vehicle'], ['±' + r.fmax + ' Hz', 'largest Doppler shift'],
    [r.err == null ? 'n/a' : (100 * r.err).toPrecision(2) + ' %', 'Doppler vs re-traced channel, worst'], [r.ms_trace + ' ms', 'one trace'], [r.ms_series + ' ms', r.n_series + ' re-traces'], ['v' + r.version, 'Propagon']]);
  // top view (square, own SVG)
  const S = 460, lo = -115, hi = 115, sx = v => (v - lo) / (hi - lo) * S, sy = v => S - (v - lo) / (hi - lo) * S;
  const path = (xs, ys) => { let d = '', pen = false; xs.forEach((x, i) => { if (x == null || ys[i] == null) { pen = false; return; } d += (pen ? 'L' : 'M') + sx(x).toFixed(1) + ' ' + sy(ys[i]).toFixed(1); pen = true; }); return d; };
  $('mv-c1').innerHTML = `<svg viewBox="0 0 ${S} ${S}" class="chart" role="img" aria-label="Top view of the city with vehicles and paths" style="max-width:${S}px;display:block;margin:auto">
    <path d="${path(r.bx, r.by)}" fill="#2a2f37" stroke="#8a93a0" stroke-width="1"/>
    <path d="${path(r.px, r.py)}" fill="none" stroke="#338ced" stroke-width="1.2" stroke-opacity="0.75"/>
    <path d="${path(r.vx, r.vy)}" fill="#fbb315" stroke="#fbb315" stroke-width="1"/>
    <path d="${path(r.ax, r.ay)}" fill="none" stroke="#fbb315" stroke-width="1.5" stroke-dasharray="3 2"/>
    <circle cx="${sx(r.tx[0])}" cy="${sy(r.tx[1])}" r="5" fill="#ffffff"/><text x="${sx(r.tx[0]) + 8}" y="${sy(r.tx[1]) - 8}" class="tick">roadside unit</text>
    <circle cx="${sx(r.rx[0])}" cy="${sy(r.rx[1])}" r="5" fill="#5fd3a5"/><text x="${sx(r.rx[0]) + 8}" y="${sy(r.rx[1]) + 16}" class="tick">user, walking east</text>
  </svg><p class="note">Grey: buildings. Yellow: vehicles, the dashed line shows where each is 2 s later. Blue: the strongest paths seen from above.</p>`;
  const cols = { LOS: '#ffffff', reflection: '#338ced', diffraction: '#9b8cff', 'off a vehicle': '#fbb315', scattering: '#5fd3a5', penetration: '#e76624' };
  lineChart($('mv-c2'), { xLabel: 'Delay (ns)', yLabel: 'Doppler (Hz)', series: Object.entries(r.groups).map(([n, g]) => ({ name: n + ' (' + g.x.length + ')', x: g.x, y: g.y, scatter: true, color: cols[n] })) });
  const nan = a => a.map(v => v === null ? NaN : v);
  lineChart($('mv-c3'), { xLabel: 'Time (ms)', yLabel: 'Channel gain (dB)', series: [{ name: 'one trace + Doppler', x: r.t, y: nan(r.h_db) }, { name: 're-traced', x: r.t_rt, y: nan(r.h_rt_db), scatter: true, markers: true, color: '#fbb315' }] });
  const top = Math.max(...r.spec_db);
  lineChart($('mv-c4'), { xLabel: 'Doppler (Hz)', yLabel: 'Power (dB)', yRange: [top - 70, top + 3], series: [{ name: 'paths', x: r.spec_f, y: r.spec_db, stems: true }] });
});

runner('br-run', async () => {
  const r = await pgCall('link_tools', { source: $('br-s').value, tool: $('br-t').value, user: Number($('br-u').value), columns: Number($('br-n').value) });
  kpi('br-kpi', [[r.paths, 'paths'], [r.clusters, 'clusters in the CDL profile'], [r.los ? 'yes' : 'no', 'line of sight'],
    [r.error < 1e-12 ? '< 1e-12' : r.error.toExponential(1), 'relative error of the response'], ['v' + r.version, 'Propagon']]);
  lineChart($('br-c1'), { xLabel: 'Delay after the first path (ns)', yLabel: 'Path gain (dB)', series: [{ name: 'paths', x: r.delay, y: r.power, scatter: true, color: '#fbb315' }] });
  lineChart($('br-c2'), { xLabel: 'Frequency offset (MHz)', yLabel: '|H| (dB)', series: [{ name: 'from the arrays', x: r.f, y: r.h, color: '#338ced' },
    { name: 'Propagon', x: r.f, y: r.ref, color: '#fbb315', dash: true }] });
  $('br-c3').textContent = r.shapes.map(s => s[0] + '\n  [' + s[1].join(', ') + ']\n  ' + s[2]).join('\n\n');
  const cell = v => String(v).padStart(9);
  $('br-c4').textContent = ['cluster', 'delay ns', 'gain dB', 'AoD', 'AoA', 'ZoD', 'ZoA'].map(cell).join('') + '\n' + r.rows.map(q => q.map(cell).join('')).join('\n');
});

runner('io-run', async () => {
  const r = await pgCall('interop_check', { tool: $('io-f').value, fc_ghz: Number($('io-g').value), max_depth: Number($('io-d').value), change: $('io-x').value });
  kpi('io-kpi', [[r.kept + ' of ' + r.total, 'paths kept by the file'], [r.matched + ' of ' + r.total, 'found again by tracing'], [r.only_new, 'new paths not in the file'],
    [r.max_db === null || Number.isNaN(r.max_db) ? 'none' : r.max_db < 0.001 ? '< 0.001 dB' : r.max_db.toFixed(1) + ' dB', 'largest path gain difference'],
    [r.ms_io + ' ms', 'write + read'], [r.ms + ' ms', 'trace again'], ['v' + r.version, 'Propagon']]);
  lineChart($('io-c1'), { xLabel: 'Delay (µs)', yLabel: 'Path gain (dB)', series: [{ name: 'from the file', x: r.imported.x, y: r.imported.y, scatter: true, color: '#fbb315' },
    { name: 'traced again', x: r.traced.x, y: r.traced.y, scatter: true, color: '#338ced' }] });
  lineChart($('io-c2'), { xLabel: 'User', yLabel: 'Total gain (dB)', series: [{ name: 'from the file', x: r.users, y: r.total_file, markers: true, color: '#fbb315' },
    { name: 'traced again', x: r.users, y: r.total_new, markers: true, color: '#338ced' }] });
  $('io-t').textContent = 'What is in ' + r.shown + ' (written: ' + r.files.map(f => f.name + ' ' + f.kb + ' kB').join(', ') + ')';
  $('io-c3').textContent = r.text;
});

let svView = null;
runner('sv-run', async () => {
  const fmt = $('sv-f').value;
  const r = await pgCall('scene_viewer', { fmt, fc_ghz: Number($('sv-g').value), max_depth: Number($('sv-d').value), radio_map: $('sv-m').value === '1', vehicles: $('sv-v').value === '1' });
  kpi('sv-kpi', [[r.triangles, 'triangles in the file'], [r.size_kb + ' kB', 'scene file'], [r.objects.length ? r.objects.join(', ') : 'none', 'vehicles'],
    [r.edges, 'diffraction edges found'], [r.paths, 'paths to 5 users'], [r.same ? 'yes' : 'no', 'same delays after the round trip'],
    [r.ms_save + ' + ' + r.ms_load + ' ms', 'write + read'], [r.ms_trace + ' ms', 'trace'], ['v' + r.version, 'Propagon']]);
  const box = $('sv-c1');
  box.innerHTML = '';
  svView = new PropagonViewer(box, r.data);
  $('sv-t').textContent = fmt === 'xml' ? 'Start of the Mitsuba XML file (meshes are PLY files beside it)' : 'Materials and mesh names in the glTF file (radio materials in extras)';
  const pre = $('sv-c2');
  pre.setAttribute('data-lang', fmt === 'xml' ? 'xml' : 'json');
  pre.textContent = r.text;
});

// ---- v2.21: terrain, measured statistics, COST 2100 ----
runner('hl-run', async () => {
  const r = await pgCall('hill_link', { height: num('hl-h'), at: num('hl-x'), fc_mhz: num('hl-f'), h_tx: num('hl-t'), clutter: $('hl-c').value });
  const last = k => r.loss[k][r.loss[k].length - 1];
  kpi('hl-kpi', [[last('ITU-R P.1812') + ' dB', 'P.1812 at 20 km'], [last('Longley-Rice') + ' dB', 'Longley-Rice at 20 km'],
    [last('Free space') + ' dB', 'free space at 20 km'], [r.blocked ? 'blocked' : 'clear', 'straight line to 20 km'], ['v' + r.version, 'Propagon']]);
  const lo = Math.min(...r.ground) - 10, hi = Math.max(...r.ground, ...r.ray) + 15;
  lineChart($('hl-c1'), { xLabel: 'Distance (km)', yLabel: 'Height (m)', unit: 'm', yRange: [lo, hi], directLabels: false,
    areas: [{ x: [...r.x, r.x[r.x.length - 1], r.x[0]], y: [...r.ground, lo, lo], color: '#13a688', name: '' }],
    series: [{ name: 'ground', x: r.x, y: r.ground, color: '#13a688' }, { name: 'straight line', x: r.x, y: r.ray, color: '#338ced' }] });
  const col = { 'ITU-R P.1812': '#338ced', 'Longley-Rice': '#e76624', 'Extended Hata': '#fbb315', 'Free space': '#13a688' };
  const all = Object.values(r.loss).flat();
  lineChart($('hl-c2'), { xLabel: 'Distance (km)', yLabel: 'Loss (dB)', unit: 'dB', yRange: [Math.min(...all) - 5, Math.max(...all) + 5], directLabels: false,
    series: Object.keys(col).map(k => ({ name: k, x: r.d, y: r.loss[k], color: col[k] })) });
});
runner('wk-run', async () => {
  const r = await pgCall('street_walk', { scenario: $('wk-s').value, fc_ghz: num('wk-f'), los: $('wk-l').value, building: $('wk-b').value, seed: num('wk-r') });
  kpi('wk-kpi', [[r.segments.length, 'channel segments'], [r.segments.filter(s => s.state === 'LOS').length, 'of them with direct view'],
    [r.median_ds + ' ns', 'median delay spread'], [Math.min(...r.loss) + ' to ' + Math.max(...r.loss) + ' dB', 'path loss'], ['v' + r.version, 'Propagon']]);
  heatmap($('wk-c1'), { z: r.pdp, x: r.delay, y: r.d, xLabel: 'Excess delay (ns)', yLabel: 'Distance walked (m)', unit: 'dB', nullLabel: 'more than 30 dB down' });
  const lo = Math.min(...r.loss) - 5, hi = Math.max(...r.loss) + 5;
  lineChart($('wk-c2'), { xLabel: 'Distance walked (m)', yLabel: 'Path loss (dB)', unit: 'dB', yRange: [lo, hi], directLabels: false,
    areas: r.segments.filter(s => s.state === 'LOS').map((s, i) => ({ x: [s.a, s.b, s.b, s.a], y: [lo, lo, hi, hi], color: '#13a688', name: i ? '' : 'direct view' })),
    series: [{ name: 'path loss', x: r.d, y: r.loss, color: '#338ced' }] });
});
runner('co-run', async () => {
  const r = await pgCall('cost_walk', { parameters: $('co-p').value, seed: num('co-s') });
  const end = r.d[r.d.length - 1];
  kpi('co-kpi', [[r.visible[0], 'clusters visible at the start'], [r.kept[r.kept.length - 1], 'of them still visible after ' + end + ' m'],
    [r.mean, 'visible on average in this set'], [r.paths, 'paths along the walk'], ['v' + r.version, 'Propagon']]);
  lineChart($('co-c1'), { xLabel: 'Distance walked (m)', yLabel: 'Clusters', unit: '', yRange: [0, Math.max(...r.visible) + 3], directLabels: false,
    series: [{ name: 'visible', x: r.d, y: r.visible, color: '#338ced' }, { name: 'visible since the start', x: r.d, y: r.kept, color: '#e76624' }] });
  heatmap($('co-c2'), { z: r.share, x: r.clusters, y: r.d, xLabel: 'Cluster', yLabel: 'Distance walked (m)', unit: 'dB', nullLabel: 'below -40 dB' });
});

let drMat = null;
runner('rv-run', async () => {
  const r = await pgCall('replay_drive', { route: $('rv-r').value, height: num('rv-h'), scenario: $('rv-m').value, seed: num('rv-s') });
  kpi('rv-kpi', [[r.p_los == null ? '-' : r.p_los + ' dB', 'median power with direct view'], [r.p_nlos == null ? '-' : r.p_nlos + ' dB', 'median power without'],
    [r.n, 'snapshots, ' + r.paths + ' paths'], [r.kb + ' kB', 'MATLAB file'], ['v' + r.version, 'Propagon']]);
  heatmap($('rv-c1'), { z: r.pdp, x: r.delay, y: r.d, xLabel: 'Delay (µs)', yLabel: 'Distance (m)', unit: 'dB', nullLabel: 'more than 55 dB down' });
  const lo = Math.min(...r.total) - 3, hi = Math.max(...r.total) + 3;
  lineChart($('rv-c2'), { xLabel: 'Distance (m)', yLabel: 'Received power (dB)', unit: 'dB', yRange: [lo, hi], directLabels: false,
    areas: r.stretches.filter(s => s.state === 'LOS').map((s, i) => ({ x: [s.a, s.b, s.b, s.a], y: [lo, lo, hi, hi], color: '#13a688', name: i ? '' : 'direct view' })),
    series: [{ name: 'received power', x: r.d, y: r.total, color: '#338ced' }] });
  drMat = r.mat; $('rv-dl').disabled = false;
});
$('rv-dl').addEventListener('click', () => {
  if (!drMat) return;
  const u8 = Uint8Array.from(atob(drMat), c => c.charCodeAt(0));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([u8], { type: 'application/octet-stream' }));
  a.download = 'propagon-drive.mat'; a.click(); URL.revokeObjectURL(a.href);
});

runner('bx-run', async () => {
  const az = num('bx-a'), el = num('bx-e');
  const r = await pgCall('steer_beam', { rows: num('bx-m'), cols: num('bx-n'), azimuth: az, elevation: el, spacing: num('bx-d') });
  kpi('bx-kpi', [[r.at + ' dBi', 'gain towards the target'], [r.peak + ' dBi', 'largest gain anywhere'], [r.peak_az + '° / ' + r.peak_el + '°', 'azimuth and elevation of the largest gain'], ['v' + r.version, 'Propagon']]);
  heatmap($('bx-c1'), { z: r.map, x: r.az, y: r.el, xLabel: 'Azimuth (deg)', yLabel: 'Elevation (deg)', unit: 'dBi' });
  lineChart($('bx-c2'), { xLabel: 'Azimuth (deg)', yLabel: 'Gain (dBi)', unit: 'dBi', directLabels: false,
    series: [{ name: 'gain', x: r.fine, y: r.cut, color: '#338ced' }, { name: 'target', x: [az, az], y: [Math.min(...r.cut), r.peak], dash: true, color: '#e76624' }] });
});

runner('fx-run', async () => {
  const cfg = $('fx-c').value;
  const r = await pgCall('fast_fading_calibration', { scenario: $('fx-s').value, config: cfg, n_ue: num('fx-n') });
  const names = { sv_max: ['Largest singular value', 'dB'], sv_min: ['Smallest singular value', 'dB'], asa: ['Azimuth spread of arrival', 'deg'], zsd: ['Zenith spread of departure', 'deg'] };
  const show = cfg === '2' ? ['sv_max', 'sv_min'] : ['asa', 'zsd'], mid = r.percent.indexOf(50);
  kpi('fx-kpi', [...show.map(m => [r.metrics[m].ours[mid] + ' ' + names[m][1], names[m][0].toLowerCase() + ', median; companies ' + r.metrics[m].median[mid]]),
    [r.metrics[show[0]].companies, 'companies in the band'], [r.users, 'users'], ['v' + r.version, 'Propagon']]);
  show.forEach((m, i) => {
    const d = r.metrics[m], q = r.percent.map(v => v / 100);
    $('fx-t' + (i + 1)).textContent = names[m][0] + ' (CDF)';
    lineChart($('fx-c' + (i + 1)), { xLabel: names[m][0] + ' (' + names[m][1] + ')', yLabel: 'CDF', unit: '', yRange: [0, 1], directLabels: false,
      areas: [{ x: d.low.concat([...d.high].reverse()), y: q.concat([...q].reverse()), color: '#e76624', name: 'middle 80 % of the companies' }],
      series: [{ name: 'Propagon', x: d.ours, y: q, color: '#338ced' }, { name: 'company median', x: d.median, y: q, dash: true, color: '#e76624' }] });
  });
});

runner('bu-run', async () => {
  const on = $('bu-e').value === '1', ex = num('bu-x'), ey = num('bu-y');
  const r = await pgCall('builder_studio', { ds_ns: num('bu-ds'), echo: on, echo_x: ex, echo_y: ey, echo_db: num('bu-p'), seed: num('bu-s') });
  kpi('bu-kpi', [[r.state, 'state of the link'], [r.drawn + ' ns', 'delay spread drawn first'], [r.ds + ' ns', on ? 'with your value and the cluster' : 'with your value'], [r.loss + ' dB', 'loss'],
    [r.n, 'clusters of the scenario'], ...(on ? [[r.echo_ns + ' ns', 'delay of the added cluster']] : []), ['v' + r.version, 'Propagon']]);
  const pad = a => { const lo = Math.min(...a), hi = Math.max(...a), d = 0.08 * (hi - lo) + 5; return [lo - d, hi + d]; };
  const map = [{ name: 'scatterers', x: r.sx, y: r.sy, scatter: true, color: '#338ced' }, { name: 'transmitter', x: [0], y: [0], scatter: true, color: '#e76624' },
    { name: 'receiver', x: [100], y: [0], scatter: true, color: '#13a688' }];
  if (on) map.push({ name: 'added cluster', x: [ex], y: [ey], scatter: true, color: '#fbb315' });
  lineChart($('bu-c1'), { xLabel: 'East (m)', yLabel: 'North (m)', unit: 'm', directLabels: false, xRange: pad(map.flatMap(m => m.x)), yRange: pad(map.flatMap(m => m.y)), series: map });
  const pick = k => r.kind.map((v, i) => v === k ? i : -1).filter(i => i >= 0);
  lineChart($('bu-c2'), { xLabel: 'Excess delay (ns)', yLabel: 'Path power (dB)', unit: 'dB', directLabels: false, xRange: [0, Math.max(...r.delay) * 1.05 + 1], yRange: pad(r.power),
    series: [['scattered paths', 0, '#338ced'], ['direct path', 1, '#13a688'], ['added cluster', 2, '#fbb315']].filter(s => pick(s[1]).length)
      .map(([name, k, color]) => ({ name, color, scatter: true, x: pick(k).map(i => r.delay[i]), y: pick(k).map(i => r.power[i]) })) });
});

runner('bt-run', async () => {
  const r = await pgCall('long_drive_paths', { transition: $('bt-t').value, seed: num('bt-s') });
  kpi('bt-kpi', [[r.paths.length, 'paths in all'], [Math.min(...r.alive) + ' to ' + Math.max(...r.alive), 'paths within 25 dB at a time'], [r.corr.both[1].toFixed(2), 'correlation 1 m apart, both ends consistent'], ['v' + r.version, 'Propagon']]);
  heatmap($('bt-c1'), { z: r.paths, x: r.s.filter((_, i) => i % 2 === 0), y: r.paths.map((_, i) => i + 1), xLabel: 'Distance driven (m)', yLabel: 'Path, in order of appearance', unit: 'dB', nullLabel: 'more than 30 dB down', height: 380 });
  lineChart($('bt-c2'), { xLabel: 'Distance between the transmitters (m)', yLabel: 'Correlation', unit: '', yRange: [-0.2, 1], directLabels: false,
    series: [{ name: 'consistent at both ends', x: r.step, y: r.corr.both }, { name: 'separate fields per transmitter', x: r.step, y: r.corr.rx, dash: true, color: '#e76624' }] });
});

runner('fm-run', async () => {
  const state = $('fm-s').value;
  const r = await pgCall('scenario_families', { group: $('fm-g').value, fc_ghz: num('fm-f'), state });
  kpi('fm-kpi', [...r.models.map(m => [m.median + ' ns', m.name + ', median delay spread']), [r.models.length * r.links, 'channels generated'], [(r.ms / 1000).toFixed(1) + ' s', 'all charts'], ['v' + r.version, 'Propagon']]);
  const dist = { xLabel: 'Distance (m, logarithmic)', xLog: true }, colors = ['#338ced', '#e76624', '#13a688', '#fbb315', '#c678dd'];
  const look = i => ({ color: colors[i], dash: i === 2 });   // the ITU-R curves often lie on top of the 3GPP ones
  lineChart($('fm-c1'), { ...dist, yLabel: 'Path loss (dB)', unit: 'dB', directLabels: false, series: r.models.map((m, i) => ({ name: m.name, ...look(i), x: r.d, y: m.pl })) });
  lineChart($('fm-c2'), { ...dist, yLabel: 'Probability', unit: '', yRange: [0, 1], directLabels: false, series: r.models.map((m, i) => ({ name: m.name, ...look(i), x: r.d, y: m.plos })) });
  $('fm-t').textContent = 'Delay spread of ' + r.links + ' generated channels per model at ' + r.d_ds + ' m, ' + (state === 'LOS' ? 'line of sight' : 'no line of sight') + ' (CDF)';
  lineChart($('fm-c3'), { xLabel: 'RMS delay spread (ns)', yLabel: 'CDF', unit: '', yRange: [0, 1], directLabels: false, series: r.models.map((m, i) => ({ name: m.name, ...look(i), x: m.ds, y: m.cdf })) });
});

runner('lm-run', async () => {
  const r = await pgCall('satellite_drive', { environment: $('lm-e').value, elevation: Number($('lm-l').value), seed: num('lm-s') });
  kpi('lm-kpi', [[r.good + ' %', 'of the way clear or lightly shadowed'], [r.dur.good + ' m', 'average clear stretch'], [r.dur.bad + ' m', 'average shadowed stretch'],
    [r.fade10 + ' %', 'of the way more than 10 dB down'], ['v' + r.version, 'Propagon']]);
  lineChart($('lm-c1'), { xLabel: 'Distance driven (m)', yLabel: 'Level (dB)', unit: 'dB', yRange: [-45, 10], directLabels: false,
    series: [{ name: 'signal', x: r.x, y: r.level }, { name: 'direct path only', x: r.x, y: r.direct, color: '#e76624' }] });
  lineChart($('lm-c2'), { xLabel: 'Level (dB)', yLabel: 'Probability below', unit: '', yRange: [0, 1], directLabels: false,
    series: [{ name: 'simulated drive', x: r.q, y: r.sim }, { name: 'ITU-R P.681 prediction', x: r.q, y: r.ref, dash: true, color: '#e76624' }] });
});

// 3.1: top view of buildings, streets, LiDAR points and road users coloured by link state
const MM_STATE = [['line of sight', '#30a46c'], ['behind a building', '#e5484d'], ['behind a road user', '#fbb315']];
function streetView(host, r) {
  host.innerHTML = '';
  const S = 560, NS = 'http://www.w3.org/2000/svg', k = S / (r.hi[0] - r.lo[0]);
  const X = v => ((v - r.lo[0]) * k).toFixed(1), Y = v => (S - (v - r.lo[1]) * k).toFixed(1);
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${S} ${S}`); svg.setAttribute('class', 'chart'); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Top view of the streets with LiDAR points and road users coloured by link state');
  const add = (tag, at) => { const e = document.createElementNS(NS, tag); for (const n in at) e.setAttribute(n, at[n]); svg.appendChild(e); return e; };
  const line = (px, py) => px.map((v, i) => X(v) + ',' + Y(py[i])).join(' ');
  add('rect', { x: 0, y: 0, width: S, height: S, fill: '#0f1216' });
  r.streets.forEach(([px, py, w]) => add('polyline', { points: line(px, py), fill: 'none', stroke: '#1d232b', 'stroke-width': w * k }));
  r.polys.forEach(([px, py]) => add('polygon', { points: line(px, py), fill: '#2a3038', stroke: '#596270', 'stroke-width': 0.6 }));
  const dots = { '#7f8b99': [], '#6db3ff': [] };
  r.px.forEach((v, i) => { if (v > r.lo[0] && v < r.hi[0] && r.py[i] > r.lo[1] && r.py[i] < r.hi[1]) dots[r.pl[i] >= 10 ? '#6db3ff' : '#7f8b99'].push(`M${X(v)} ${Y(r.py[i])}h1.3v1.3h-1.3z`); });
  for (const c in dots) add('path', { d: dots[c].join(''), fill: c, 'fill-opacity': c === '#6db3ff' ? 1 : 0.55 });
  r.users.forEach(u => {
    const c = MM_STATE[u.state][1];
    const e = add('polygon', { points: line(u.x, u.y), fill: c, 'fill-opacity': 0.75, stroke: c, 'stroke-width': u.name === r.host ? 4 : 2 });
    const t = document.createElementNS(NS, 'title');
    t.textContent = `${u.name}: ${MM_STATE[u.state][0]}` + (u.gain === null ? ', no path' : `, ${u.gain} dB, beam ${u.beam + 1} of 32`);
    e.appendChild(t);
  });
  add('path', { d: `M${X(r.rsu[0])},${Y(r.rsu[1])} m0,-9 l8,14 h-16 z`, fill: '#ffffff', stroke: '#0a0c0f', 'stroke-width': 1.5 });
  host.appendChild(svg);
  const p = document.createElement('p'); p.className = 'tick'; p.style.margin = '6px 0 0';
  p.innerHTML = MM_STATE.map(([n, c]) => `<span style="color:${c}">&#9632;</span> ${n}`).join(' &nbsp; ') +
    ' &nbsp; <span style="color:#6db3ff">&#9632;</span> LiDAR points on road users &nbsp; &#9650; roadside unit. Point at a road user for its channel.';
  host.appendChild(p);
}
runner('mm-run', async () => {
  const r = await pgCall('multimodal_scene', { place: $('mm-place').value, sensor: $('mm-s').value, picture: $('mm-pic').value,
    vehicles: num('mm-v'), people: num('mm-p'), frame: num('mm-t'), fog: num('mm-f') });
  $('mm-img').src = 'data:image/png;base64,' + r.png;
  const n = r.users.length, of = s => r.users.filter(u => u.state === s).length, share = s => n ? Math.round(100 * of(s) / n) + ' %' : 'n/a';
  kpi('mm-kpi', [[n, 'road users now'], [share(0), 'in line of sight'], [share(1), 'behind a building'], [share(2), 'behind a road user'],
    [r.n_boxes, 'road users in the picture'], [r.n_lidar.toLocaleString('en-US'), 'LiDAR points'],
    [r.clearance === null ? 'n/a' : r.clearance + ' m', 'closest two vehicles'], [r.ms_traffic + ' ms', '40 s of traffic'],
    [r.ms_record + ' ms', 'sensors and channels'], ['v' + r.version, 'Propagon']]);
  streetView($('mm-c1'), r);
  const seen = r.users.filter(u => u.gain !== null);
  if (seen.length) lineChart($('mm-c2'), { xLabel: 'Distance (m)', yLabel: 'Path gain (dB)', unit: 'dB', directLabels: false,
    series: MM_STATE.map(([name, color], s) => ({ name, color, scatter: true, x: seen.filter(u => u.state === s).map(u => u.d), y: seen.filter(u => u.state === s).map(u => u.gain) })).filter(s => s.x.length) });
  else $('mm-c2').innerHTML = '<p class="tick">No road user has a path at this moment.</p>';
});

runner('im-run', async () => {
  const r = await pgCall('images_and_maps', { view: $('im-v').value, absorber: $('im-a').value === '1', rays: Number($('im-n').value),
    azimuth: num('im-az'), elevation: num('im-el'), width: Number($('im-w').value) });
  $('im-img').src = 'data:image/png;base64,' + r.png;
  const lost = r.before.reduce((a, b) => a + b, 0) - r.after.reduce((a, b) => a + b, 0);
  kpi('im-kpi', [[r.w + ' x ' + r.h, 'image (pixels)'], [r.ms_img + ' ms', 'image'], [r.rays.toLocaleString('en-US'), 'rays for the map'], [r.ms_map + ' ms', 'radio map'],
    [r.cells, 'street cells'], [r.coverage + ' %', 'cells above -100 dBm'], [lost, 'paths removed by the absorber (4 users)'], ['v' + r.version, 'Propagon']]);
  heatmap($('im-c1'), { z: r.z, x: r.x, y: r.x, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dBm', polys: r.polys,
    points: { x: [-42], y: [-42], name: 'transmitter (10 m)' }, nullLabel: 'inside a building or no ray', height: 400 });
});

runner('fw-run', async () => {
  const near = $('fw-n').value, r = await pgCall('full_wave', { antenna: $('fw-a').value, neighbour: near, gap_cm: num('fw-g') });
  const b = await pgCall('object_shadow', { size: Number($('fw-w').value) });
  const ohm = z => z[0].toFixed(0) + (z[1] < 0 ? ' − j' : ' + j') + Math.abs(z[1]).toFixed(0) + ' Ω', what = near === 'head' ? 'next to the head' : 'next to the plate';
  const mid = Math.floor(r.f_mhz.length / 2), top = r.g || r.g0;
  kpi('fw-kpi', [[ohm(r.z0), 'impedance, alone'], ...(r.g ? [[ohm(r.z), 'impedance, ' + what]] : []), [r.eff.toFixed(0) + ' %', 'of the power is radiated'],
    [Math.max(...top).toFixed(1) + ' dBi', 'largest gain in the plane'], [r.s11[r.s11.length - 1][mid].toFixed(1) + ' dB', 'reflected at 900 MHz'],
    [b.deepest + ' dB', 'deepest shadow of the ' + b.width_cm + ' cm box'], [r.unknowns + ' and ' + b.unknowns, 'unknowns'], [r.ms + ' and ' + b.ms + ' ms', 'solver time'], ['v' + r.version, 'Propagon']]);
  const pair = (a, c, x) => c ? [{ name: 'Alone', x, y: a, dash: true, color: '#fbb315' }, { name: what[0].toUpperCase() + what.slice(1), x, y: c, color: '#338ced' }] : [{ name: 'Alone', x, y: a, color: '#fbb315' }];
  lineChart($('fw-c1'), { xLabel: 'Frequency (MHz)', yLabel: 'Reflected power, S11 (dB)', unit: 'dB', directLabels: false, series: pair(r.s11[0], r.s11[1], r.f_mhz) });
  lineChart($('fw-c2'), { xLabel: near === 'none' ? 'Azimuth (degrees)' : 'Azimuth (degrees, 0 = towards the ' + near + ')', yLabel: 'Gain (dBi)', unit: 'dBi', xRange: [-180, 180], yRange: [Math.max(-25, Math.min(...r.g0, ...top) - 2), Math.max(...r.g0, ...top) + 2], directLabels: false, series: pair(r.g0, r.g, r.az) });
  heatmap($('fw-c3'), { z: r.e, x: r.x, y: r.y, xLabel: 'x (cm)', yLabel: 'y (cm)', unit: 'dBV/m', hi: r.e_hi, floor: 35, height: 400, polys: r.outline ? [r.outline] : [], polyColor: '#ffffff', polyWidth: 2, nullLabel: 'inside the ball' });
  lineChart($('fw-c4'), { xLabel: 'Position of the receiver (m)', yLabel: 'Change against no box (dB)', unit: 'dB', directLabels: false, xRange: [-0.8, 0.8], series: [
    { name: 'Ray tracer with the solved box', x: b.y, y: b.full.map(v => v ?? NaN), color: '#338ced' }, { name: 'Ray tracer alone, edge diffraction', x: b.y, y: b.rays.map(v => v ?? NaN), dash: true, color: '#e76624' }] });
});

runner('wl-run', async () => {
  const w = $('wl-w').value, r = await pgCall('wall_inside', { wall: w, fc_ghz: Number($('wl-f').value), pol: $('wl-p').value, angle: num('wl-a') });
  const other = { blocks: 'Solid concrete', studs: 'Boards without studs', bars: 'Concrete without bars', window: 'Glass without coating' }[w], split = r.n_dir > 2;
  kpi('wl-kpi', [[r.loss + ' dB', 'loss straight through'], ...(split ? [[r.loss_all + ' dB', 'loss with all directions added']] : []), [r.loss_solid + ' dB', other.toLowerCase()],
    [r.absorbed + ' %', 'of the power heats the wall'], [r.n_dir, 'directions with over 0.1 % of the power'], [r.unknowns.toLocaleString('en-US'), 'unknowns'],
    [r.ms_one + ' ms', 'one solution'], [r.solves + ' in ' + (r.ms / 1000).toFixed(1) + ' s', 'solutions for the charts'], ['v' + r.version, 'Propagon']]);
  heatmap($('wl-c1'), { z: r.z, x: r.q, y: r.x, xLabel: 'Across the wall (cm)', yLabel: 'Along the wall (cm)', unit: 'dB', hi: 6, floor: 36, height: 430, polys: r.edges, polyColor: '#ffffff', polyWidth: 1.2 });
  const stem = (name, d, color) => ({ name, color, stems: true, x: d.map(v => v[0]), y: d.map(v => v[1]) });
  lineChart($('wl-c2'), { xLabel: 'Direction, 0 = square to the wall (degrees)', yLabel: 'Share of the arriving power (%)', unit: '%', xRange: [-90, 90], yRange: [0, Math.max(...r.go.map(v => v[1]), ...r.back.map(v => v[1])) * 1.1], directLabels: false, height: 430,
    series: [stem('Through the wall', r.go, '#338ced'), stem('Reflected', r.back, '#fbb315')] });
  const three = (x, a, b, xs, c) => [{ name: 'Solved wall, straight through', x, y: a, color: '#338ced' }, ...(w === 'window' ? [] : [{ name: 'Solved wall, all directions', x, y: b, color: '#e76624' }]), { name: other, x: xs, y: c, dash: true, color: '#fbb315' }];
  lineChart($('wl-c3'), { xLabel: 'Direction of the wave (degrees)', yLabel: 'Loss (dB)', unit: 'dB', directLabels: false, xRange: [0, 70], series: three(r.ang, r.a_wall, r.a_all, r.fine, r.a_solid) });
  lineChart($('wl-c4'), { xLabel: 'Carrier frequency (GHz)', yLabel: 'Loss (dB)', unit: 'dB', directLabels: false, series: three(r.f, r.f_wall, r.f_all, r.f, r.f_solid) });
});

$('pf-p').onchange = () => { const names = { car: ['Front of the roof', 'Middle of the roof', 'Rear of the roof'], aircraft: ['3 m ahead of the middle', 'Near the middle', '1 m behind the middle'],
  tower: ['30 cm from the tower', '80 cm from the tower', '1.5 m from the tower'] }[$('pf-p').value]; [...$('pf-w').options].forEach((o, i) => { o.textContent = names[i]; }); };
runner('pf-run', async () => {
  const what = $('pf-p').value, fc = Number($('pf-f').value), r = await pgCall('installed_antenna', { platform: what, place: $('pf-w').value, fc_ghz: fc });
  const m = await pgCall('mast_shadow', { radius_cm: num('pf-r'), material: $('pf-m').value, fc_ghz: fc, pol: $('pf-q').value });
  const nan = v => v.map(q => q ?? NaN), side = r.top_az === 0 ? 'ahead' : Math.abs(r.top_az) + '° from the front';
  kpi('pf-kpi', [[r.top + ' dBi', 'largest gain, ' + Math.abs(r.top_el) + '° ' + (r.top_el < 0 ? 'below' : 'above') + ' the horizon, ' + side], [r.low + ' to ' + r.high + ' dBi', 'all around near the horizon'],
    [r.facets.toLocaleString('en-US') + ' and ' + r.edges, 'lit pieces of metal and of edges'], [r.ms + ' ms', 'whole pattern'], [m.wide + ' wavelengths', 'width of the mast'],
    [m.deepest + ' dB', 'deepest shadow 3 m behind it'], [m.n_creep, 'creeping waves at one receiver, with the ground'], [m.ms_rt + ' ms', 'street with the mast'], ['v' + r.version, 'Propagon']]);
  const base = what === 'tower' ? 'Dipole alone' : 'Antenna over an endless plane';
  const cut = c => [{ name: base, x: r.a, y: nan(c[2]), dash: true, color: '#fbb315' }, { name: 'Without the waves from edges', x: r.a, y: nan(c[0]), color: '#e76624' }, { name: 'With edges', x: r.a, y: nan(c[1]), color: '#338ced' }].filter((s, i) => i !== 1 || r.edges);
  const lim = c => { const all = c.flat().filter(v => v !== null), hi = Math.max(...all); return [Math.max(hi - 35, Math.min(...all) - 1), hi + 2]; };
  lineChart($('pf-c1'), { xLabel: 'Angle from straight up (degrees, positive to the front)', yLabel: 'Gain (dBi)', unit: 'dBi', xRange: [-180, 180], yRange: lim(r.vert), directLabels: false, series: cut(r.vert) });
  $('pf-t2').textContent = 'Gain all around, ' + (r.down === 90 ? 'on the horizon' : Math.abs(r.down - 90) + ' degrees ' + (r.down > 90 ? 'below' : 'above') + ' the horizon');
  lineChart($('pf-c2'), { xLabel: 'Azimuth (degrees, 0 = ' + (what === 'tower' ? 'away from the tower' : 'to the front') + ')', yLabel: 'Gain (dBi)', unit: 'dBi', xRange: [-180, 180], yRange: lim(r.hor), directLabels: false, series: cut(r.hor) });
  heatmap($('pf-c3'), { z: r.z, x: r.az, y: r.el, xLabel: 'Azimuth (degrees)', yLabel: 'Angle above the horizon (degrees)', unit: 'dBi', hi: r.top, floor: 30, height: 400 });
  // side view: the pattern as a curve around the antenna, 30 dB from the center to the largest gain
  const [cx, cz, half] = { car: [0, 1.4, 4], aircraft: [0, -1, 8.5], tower: [0, 0, 7.5] }[what], size = { car: 2.1, aircraft: 4.2, tower: 3.6 }[what], hi = Math.max(...r.vert[1]);
  const around = v => { const q = r.a.map((a, i) => [a * Math.PI / 180, v[i] === null ? NaN : Math.max(0, 1 + (v[i] - hi) / 30) * size]); return { x: q.map(([a, d]) => r.at[0] + d * Math.sin(a)), y: q.map(([a, d]) => r.at[1] + d * Math.cos(a)) }; };
  lineChart($('pf-c6'), { xLabel: 'Front is to the right (m)', yLabel: 'Height (m)', unit: 'm', xRange: [cx - half, cx + half], yRange: [cz - half / 1.748, cz + half / 1.748], directLabels: false,
    areas: [{ name: { car: 'Car', aircraft: 'Aircraft', tower: 'Tower' }[what], x: r.shape.flatMap(o => [...o[0], o[0][0]]), y: r.shape.flatMap(o => [...o[1], o[1][0]]), color: '#9aa3ae', opacity: 0.55 }], series: [{ name: base, ...around(r.vert[2]), dash: true, color: '#fbb315' }, { name: 'On the platform', ...around(r.vert[1]), color: '#338ced' }] });
  heatmap($('pf-c4'), { z: m.z, x: m.x, y: m.y, xLabel: 'Along the wave (cm)', yLabel: 'Across (cm)', unit: 'dB', hi: 3, floor: 30, height: 400, polys: [m.outline], polyColor: '#ffffff', polyWidth: 2, nullLabel: 'inside the mast' });
  lineChart($('pf-c5'), { xLabel: 'Position to the side (cm)', yLabel: 'Change against no mast (dB)', unit: 'dB', yRange: [Math.min(-20, m.deepest - 8), 5], directLabels: false, series: [
    { name: 'Round mast, with creeping waves', x: m.s, y: nan(m.round), color: '#338ced' }, { name: 'Square post of the same width, one diffraction at an edge', x: m.s, y: nan(m.square), dash: true, color: '#e76624' }] });
});

// 7.4: a moving body in front of a radar
let mbData = null, mbTimer = null;
const mbColor = t => { const c = [[128, 137, 149], [51, 140, 237], [231, 102, 36]], q = Math.max(0, Math.min(1.9999, 2 * t)), i = Math.floor(q); return 'rgb(' + c[i].map((v, k) => Math.round(v + (c[i + 1][k] - v) * (q - i))).join(',') + ')'; };
// The parts of the body as lines, colored by their speed towards the radar or away from it: gray 0, blue half of "top", orange "top" or more.
function mbBody(host, shapes, all, view, top) {
  const W = 640, H = 340, xs = all.flatMap(k => k.flatMap(p => p[2])), ys = all.flatMap(k => k.flatMap(p => p[3])).concat(view === 'above' ? [] : [0]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)], sc = Math.min((W - 60) / (x1 - x0), (H - 76) / (y1 - y0));
  const flip = view === 'radar' ? -1 : 1, X = v => W / 2 + flip * (v - (x0 + x1) / 2) * sc, Y = v => 14 + (y1 - v) * sc, f = v => +v.toFixed(1);
  const part = ([name, closed, x, y, v]) => { const c = mbColor(Math.abs(v) / top), pts = x.map((q, i) => f(X(q)) + ',' + f(Y(y[i]))).join(' ');
    return `<${closed ? 'polygon' : 'polyline'} points="${pts}" fill="${closed ? c : 'none'}" fill-opacity="0.2" stroke="${c}" stroke-width="2" stroke-linejoin="round"><title>${name}: ${v.toFixed(1)} m/s</title></${closed ? 'polygon' : 'polyline'}>`; };
  const bar = Array.from({ length: 40 }, (_, i) => `<rect x="${W / 2 - 100 + 5 * i}" y="${H - 42}" width="5.5" height="9" fill="${mbColor(i / 39)}"/>`).join('');
  const text = (x, y, t, a) => `<text x="${x}" y="${y}" text-anchor="${a || 'middle'}" class="tick">${t}</text>`, n = v => +v.toFixed(1);
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="Drawing of the moving body">` + (view === 'above' ? '' : `<line x1="20" x2="${W - 20}" y1="${Y(0)}" y2="${Y(0)}" class="axis"/>`)
    + shapes.map(part).join('') + bar + text(W / 2 - 100, H - 20, 0) + text(W / 2, H - 20, n(top / 2)) + text(W / 2 + 100, H - 20, n(top) + ' m/s')
    + text(W / 2, H - 4, 'speed towards the radar or away from it') + (view === 'radar' ? '' : text(20, H - 34, '◂ to the radar', 'start')) + '</svg>';
}
function mbShow() {
  const r = mbData, k = Math.min(Number($('mb-k').value), r.moments.length - 1), t = r.moments[k], ms = r.moments[r.moments.length - 1] < 0.2, u = ms ? 1000 : 1, name = ms ? 'Time (ms)' : 'Time (s)';
  $('mb-at').textContent = ms ? (t * 1000).toFixed(1) + ' ms' : t.toFixed(2) + ' s';
  const mark = y => [[[t * u, t * u], [y[0], y[y.length - 1]]]], base = { unit: 'dB', lo: 0, hi: r.snr, polyColor: '#fbb315', polyWidth: 1.5 };
  heatmap($('mb-c1'), { ...base, z: r.spectrum, x: r.time.map(v => v * u), y: r.speeds, xLabel: name, yLabel: 'Speed towards the radar (m/s)', polys: mark(r.speeds) });
  heatmap($('mb-c4'), { ...base, hi: null, z: r.ranges, x: r.range_time.map(v => v * u), y: r.range, xLabel: name, yLabel: 'Distance (m)', polys: mark(r.range) });
  heatmap($('mb-c3'), { ...base, z: r.maps[k], x: r.range, y: r.map_speed, xLabel: 'Distance (m)', yLabel: 'Speed towards the radar (m/s)' });
  mbBody($('mb-c2'), r.shapes[k], r.shapes, r.view, r.scale);
}
const mbStop = () => { clearInterval(mbTimer); mbTimer = null; $('mb-play').textContent = 'Play'; };
$('mb-t').onchange = () => { $('mb-v').value = { walk: 1.4, run: 3, cyclist: 5, car: 8, drone: 3 }[$('mb-t').value]; };
$('mb-k').oninput = () => { if (mbData) { mbStop(); mbShow(); } };
$('mb-play').onclick = () => {
  if (mbTimer) return mbStop();
  if (!mbData) return $('mb-run').click();
  const last = mbData.moments.length - 1;
  if (Number($('mb-k').value) >= last) $('mb-k').value = 0;
  $('mb-play').textContent = 'Stop';
  mbTimer = setInterval(() => { const k = Number($('mb-k').value) + 1; if (k > last) return mbStop(); $('mb-k').value = k; mbShow(); }, 160);
};
runner('mb-run', async () => {
  mbStop();
  const what = $('mb-t').value, r = await pgCall('moving_body', { target: what, speed: num('mb-v'), way: $('mb-w').value, street: Boolean($('mb-s').value) });
  mbData = { ...r, snr: Math.round(r.snr), scale: what === 'drone' ? 60 : Math.max(2 * r.speed, 1) };
  $('mb-k').max = r.moments.length - 1; $('mb-k').value = Math.floor(r.moments.length / 2);
  $('mb-t2').textContent = 'The body at this moment, ' + { side: 'from the side', radar: 'seen from the radar', above: 'from above' }[r.view];
  kpi('mb-kpi', [[r.speed + ' m/s', 'speed of the body'], [r.fast.toFixed(1) + ' m/s', 'fastest echo' + (r.speed > 0 && what !== 'drone' ? ', ' + (r.fast / r.speed).toFixed(1) + ' times the body' : '')], [r.distance[0].toFixed(1) + ' to ' + r.distance[r.distance.length - 1].toFixed(1) + ' m', 'distance from the radar'],
    [r.parts, 'moving parts'], [Math.round(r.snr) + ' dB', 'strongest echo over the noise'], ['±' + r.top.toFixed(1) + ' m/s', 'speeds this radar can tell apart'], [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  mbShow();
});

// 7.5: trees between a base station and a phone
runner('tl-run', async () => {
  const r = await pgCall('tree_link', { fc_ghz: Number($('tl-f').value), plan: $('tl-p').value, kind: $('tl-k').value, wind: num('tl-w') });
  const lo = -5 * Math.ceil(Math.min(40, -Math.min(...r.along)) / 5 + 1), dB = v => v <= -199 ? 'none' : v.toFixed(1) + ' dB', low = Math.max(-70, Math.min(...r.along, ...r.alone));
  kpi('tl-kpi', [[r.depth + ' m', 'of the direct way are inside a crown'], [r.loss + ' dB', 'lost per meter of it'], [r.scattered_share + ' %', 'of the lost power is scattered, the rest becomes heat'],
    [dB(r.direct), 'left of the direct wave'], [dB(r.scattered), 'scattered by leaves and branches'], [r.spread + ' dB', 'spread of the level in the wind'], [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  heatmap($('tl-c1'), { z: r.z, x: r.x, y: r.y, hi: 0, lo, unit: 'dB', xLabel: 'Distance from the base station (m)', yLabel: 'Sideways (m)', polys: r.crowns, polyColor: '#e76624', polyWidth: 2,
    points: { x: [r.tx[0], r.phone[0]], y: [r.tx[1], r.phone[1]], name: 'base station and phone' } });
  lineChart($('tl-c2'), { xLabel: 'Distance from the base station (m)', yLabel: 'Level against open space (dB)', unit: 'dB', yRange: [low - 2, 4], directLabels: false, series: [
    { name: 'Everything that arrives', x: r.x, y: r.along, color: '#338ced' }, { name: 'Direct wave alone', x: r.x, y: r.alone.map(v => v < low ? NaN : v), dash: true, color: '#fbb315' }] });
  const mid = r.wave.reduce((a, b) => a + b, 0) / r.wave.length;
  lineChart($('tl-c3'), { xLabel: 'Time (s)', yLabel: 'Level against open space (dB)', unit: 'dB', yRange: [Math.min(mid - 12, ...r.wave) - 1, Math.max(mid + 8, ...r.wave) + 1], directLabels: false, series: [{ name: 'Level at the phone', x: r.t, y: r.wave, color: '#338ced' }] });
  const top = Math.max(...r.power, ...r.direct_power), use = r.power.map((v, i) => i).filter(i => r.power[i] > top - 45), keep = r.direct_power.map((v, i) => i).filter(i => r.direct_power[i] > top - 45);
  const reach = Math.min(180, Math.max(20, ...use.map(i => Math.abs(r.az[i]))) * 1.05);
  lineChart($('tl-c4'), { xLabel: 'Direction (degrees, 0 = towards the base station)', yLabel: 'Level of each path (dB)', unit: 'dB', xRange: [-reach, reach], directLabels: false, series: [
    { name: 'Scattered paths', x: use.map(i => r.az[i]), y: use.map(i => r.power[i]), scatter: true, color: '#338ced' }].concat(keep.length ? [{ name: 'Direct wave, also around the trunk', x: keep.map(i => r.direct_az[i]), y: keep.map(i => r.direct_power[i]), scatter: true, color: '#e76624' }] : []) });
});

// 7.5: a recorded rain event on a link of any frequency and length
let rlData = null;
runner('rl-run', async () => {
  if (!rlData) rlData = await (await fetch('../data/fullwave-volumes.json')).json();
  const e = rlData.series[$('rl-e').value], km = num('rl-l'), f = num('rl-f'), margin = num('rl-m'), r = await pgCall('rain_link', { rate: e.rate, fc_ghz: f, km, margin_db: margin });
  const t = e.rate.map((v, i) => i / 60), same = Math.abs(f - 38) <= 1 && Math.abs(km - 1.85) < 0.01, clean = a => a.map(v => v == null ? NaN : v);
  kpi('rl-kpi', [[Math.max(...r.largest) + ' dB', 'largest loss'], [Math.max(...r.out) + ' min', 'with more than ' + margin + ' dB'], [r.rate_max + ' mm/h', 'strongest rain, mean over the link'], [r.mm + ' mm', 'of rain in ' + (e.rate.length / 60).toFixed(0) + ' hours'],
    [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  lineChart($('rl-c1'), { xLabel: 'Time (h)', yLabel: 'Loss (dB)', unit: 'dB', directLabels: false, series: [{ name: 'Computed, horizontal', x: t, y: r.h, color: '#338ced' }, { name: 'Computed, vertical', x: t, y: r.v, color: '#00a888' }]
    .concat(same ? [{ name: 'Measured at 38 GHz, horizontal', x: t, y: clean(e.measured[0]), dash: true, color: '#fbb315' }] : []).concat([{ name: 'Margin', x: [0, t[t.length - 1]], y: [margin, margin], dash: true, color: '#808995' }]) });
  lineChart($('rl-c2'), { xLabel: 'Time (h)', yLabel: 'Rain rate (mm/h)', unit: 'mm/h', directLabels: false, series: [{ name: 'Rain rate, mean over the link', x: t, y: e.rate, color: '#338ced' }] });
  lineChart($('rl-c4'), { xLabel: 'Margin (dB)', yLabel: 'Minutes with more loss', unit: 'min', directLabels: false, series: [{ name: 'Horizontal', x: r.levels, y: r.minutes[1], color: '#338ced' }, { name: 'Vertical', x: r.levels, y: r.minutes[0], color: '#00a888' }] });
  lineChart($('rl-c3'), { xLabel: 'Rain rate (mm/h)', yLabel: 'Loss (dB/km)', unit: 'dB/km', directLabels: false, series: [{ name: 'Horizontal', x: r.steps, y: r.db.map(v => v[1]), color: '#338ced' }, { name: 'Vertical', x: r.steps, y: r.db.map(v => v[0]), color: '#00a888' },
    { name: 'ITU-R P.838, horizontal', x: r.steps, y: r.itu.map(v => v[1]), dash: true, color: '#fbb315' }] });
});

// 7.6: a room or a corridor traced once for a whole band
runner('wv-run', async () => {
  const n = Number($('wv-n').value), r = await pgCall('band_room', { band: $('wv-b').value, walls: $('wv-w').value, place: $('wv-p').value, antennas: n }), few = v => v > 100 ? 'over 100 %' : v + ' %';
  kpi('wv-kpi', [[r.paths, 'paths, searched once'], [r.used, 'frequencies traced'], [few(r.miss_one), 'error with one strength per path'], [r.miss_many + ' %', 'error with ' + r.copies + ' copies of each path'],
    [r.slope + ' dB', 'more power at the low end'], ...(n > 1 ? [[-r.edge + ' dB', 'lost by the beam at the worse end']] : []), [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  lineChart($('wv-c1'), { xLabel: 'Time after the pulse is sent (ns)', yLabel: 'Level (dB)', unit: 'dB', yRange: [-60, 2], directLabels: false, series: [
    { name: 'Whole band', x: r.t, y: r.band, color: '#338ced' }, { name: 'One strength per path', x: r.t, y: r.one, dash: true, color: '#fbb315' }] });
  const colors = ['#338ced', '#e76624', '#00a888', '#fbb315'];
  lineChart($('wv-c2'), { xLabel: 'Frequency (GHz)', yLabel: 'Level against open space (dB)', unit: 'dB', yRange: [Math.max(-60, Math.min(...r.curves.flat()) - 2), 5], directLabels: false, series: r.curves.map((c, i) => ({ name: r.strongest[i], x: r.f, y: c, color: colors[i] })) });
  if (n > 1) heatmap($('wv-c3'), { z: r.beam, x: r.ff, y: r.turn, hi: 10 * Math.log10(n), lo: 10 * Math.log10(n) - 25, unit: 'dB', xLabel: 'Frequency (GHz)', yLabel: 'Direction (degrees)' });
  else $('wv-c3').innerHTML = '<p class="tick">One antenna sends in all directions. Choose 16 or 64 antennas to see how the beam turns over the band.</p>';
  lineChart($('wv-c4'), { xLabel: 'Frequency (GHz)', yLabel: 'Channel gain (dB)', unit: 'dB', directLabels: false, series: [
    { name: 'Whole band', x: r.g, y: r.H, color: '#338ced' }, { name: 'One strength per path', x: r.g, y: r.G, dash: true, color: '#fbb315' }] });
});

// 7.7: somebody walks through a link
function pwBody(host, r) {
  const W = 640, H = 400, x0 = -1.6, x1 = 1.6, sc = (W - 40) / (x1 - x0), X = v => +(W / 2 + v * sc).toFixed(1), Y = v => +(H - 44 - v * (H - 62) / 2.0).toFixed(1), k = (H - 62) / 2.0;
  const X1 = v => +(W / 2 + v * k).toFixed(1), top = Math.max(...r.points.map(p => p[2])), shape = ([x, y]) => `<polygon points="${x.map((v, i) => X1(v) + ',' + Y(y[i])).join(' ')}" fill="#3a3f47" stroke="#69707b" stroke-width="1"/>`;
  const dot = ([y, z, s]) => { const q = Math.max(0.12, 1 + (s - top) / 30); return `<circle cx="${X1(y)}" cy="${Y(z)}" r="${(3 + 9 * q).toFixed(1)}" fill="#e76624" fill-opacity="0.75" stroke="#fff" stroke-width="1.2"><title>${s.toFixed(1)} dB against the empty link</title></circle>`; };
  const text = (x, y, t, a) => `<text x="${x}" y="${y}" text-anchor="${a || 'middle'}" class="tick">${t}</text>`;
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="The body seen from the transmitter, with the places where waves pass">`
    + `<line x1="20" x2="${W - 20}" y1="${Y(0)}" y2="${Y(0)}" class="axis"/>` + r.parts.map(shape).join('') + [...r.points].reverse().map(dot).join('')
    + text(W / 2, H - 14, 'strongest wave: ' + top.toFixed(1) + ' dB against the empty link') + '</svg>';
}
runner('pw-run', async () => {
  const who = $('pw-w').value, r = await pgCall('person_in_link', { fc_ghz: Number($('pw-f').value), who, distance: Number($('pw-d').value) }), low = r.screen ? Math.min(...r.screen) : null;
  kpi('pw-kpi', [[r.deepest + ' dB', 'at the darkest moment'], [r.below + ' ms', 'more than 3 dB below the empty link'], ['+' + r.highest + ' dB', 'at most, beside the shadow'], ...(low === null ? [] : [[low.toFixed(1) + ' dB', 'darkest with the 3GPP screen']]),
    [r.points.length, 'waves at the darkest moment'], [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  lineChart($('pw-c1'), { xLabel: 'Time from the middle of the link (s)', yLabel: 'Level against the empty link (dB)', unit: 'dB', yRange: [Math.min(-12, r.deepest - 3, ...(r.screen || [])), 5], directLabels: false, series: [
    { name: who === 'cyclist' ? 'Cyclist' : who === 'two' ? 'Two people' : 'Person', x: r.t, y: r.level, color: '#338ced' }, ...(r.screen ? [{ name: 'Flat screen of the 3GPP model', x: r.t, y: r.screen, dash: true, color: '#fbb315' }] : [])] });
  heatmap($('pw-c2'), { z: r.wall, x: r.y, y: r.z, hi: 3, floor: 40, unit: 'dB', height: 400, xLabel: 'Across the link (m)', yLabel: 'Height (m)', polys: r.outlines, polyColor: '#ffffff', polyWidth: 1, points: { x: [0], y: [1.2] } });
  pwBody($('pw-c3'), r);
  const far = Math.max(...r.points.map(p => p[3])), weak = Math.min(...r.points.map(p => p[2]));
  lineChart($('pw-c4'), { xLabel: 'Extra length of the way (cm)', yLabel: 'Level against the empty link (dB)', unit: 'dB', height: 400, xRange: [0, 1.08 * far], yRange: [weak - 8, 0], directLabels: false, series: [{ name: 'One wave', x: r.points.map(p => p[3]), y: r.points.map(p => p[2]), stems: true, color: '#e76624' }] });
});

// 7.7: the wave of an antenna over the skin of a person
const obColor = t => { const c = [[24, 28, 34], [16, 46, 102], [51, 140, 237], [207, 226, 255]], q = Math.max(0, Math.min(0.9999, t)) * 3, i = Math.floor(q); return c[i].map((v, k) => v + (c[i + 1][k] - v) * (q - i)); };
function obBody(host, r, f) {
  const W = 640, H = 470, D = 2, hi = Math.round(-15 - 28 * Math.log10(f / 2.45)), lo = hi - 70, n = r.vertices.length / 3, V = r.vertices, F = r.faces, m = F.length / 3;
  host.innerHTML = '<canvas width="' + W * D + '" height="' + H * D + '" style="width:100%;height:auto;touch-action:pan-y;cursor:grab" role="img" aria-label="Front and back of the body, colored by the level of the wave"></canvas>';
  const cv = host.firstChild, g = cv.getContext('2d'), sc = (H - 78) / 1.8, mid = [0, 1].map(k => V.reduce((s, v, i) => i % 3 === k ? s + v : s, 0) / n);
  const N = [], L = [];                                                        // normals and level of every triangle
  for (let f = 0; f < m; f++) {
    const [a, b, c] = [F[3 * f], F[3 * f + 1], F[3 * f + 2]].map(i => [V[3 * i], V[3 * i + 1], V[3 * i + 2]]), u = b.map((v, k) => v - a[k]), w = c.map((v, k) => v - a[k]);
    const q = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], s = Math.hypot(...q) || 1;
    N.push(q.map(v => v / s)); L.push((r.level[F[3 * f]] + r.level[F[3 * f + 1]] + r.level[F[3 * f + 2]]) / 3);
  }
  const view = (turn, x0) => {                                                 // looking at the person from the direction "turn" (0: from the front)
    const c = Math.cos(turn), s = Math.sin(turn), across = (x, y) => -(x - mid[0]) * s + (y - mid[1]) * c, depth = (x, y) => (x - mid[0]) * c + (y - mid[1]) * s;
    const X = i => D * (x0 + sc * across(V[3 * i], V[3 * i + 1])), Y = i => D * (H - 52 - sc * V[3 * i + 2]), order = [];
    for (let f = 0; f < m; f++) { const out = N[f][0] * c + N[f][1] * s; if (out > 0) order.push([depth(V[3 * F[3 * f]], V[3 * F[3 * f] + 1]) + depth(V[3 * F[3 * f + 1]], V[3 * F[3 * f + 1] + 1]) + depth(V[3 * F[3 * f + 2]], V[3 * F[3 * f + 2] + 1]), f, out]); }
    order.sort((a, b) => a[0] - b[0]);
    for (const [, f, out] of order) {
      const light = 0.62 + 0.38 * Math.pow(out, 0.7), col = obColor((L[f] - lo) / (hi - lo)).map(v => Math.round(v * light + 14 * light));
      g.fillStyle = g.strokeStyle = 'rgb(' + col.join(',') + ')'; g.beginPath(); g.moveTo(X(F[3 * f]), Y(F[3 * f])); g.lineTo(X(F[3 * f + 1]), Y(F[3 * f + 1])); g.lineTo(X(F[3 * f + 2]), Y(F[3 * f + 2])); g.closePath(); g.fill(); g.lineWidth = 1; g.stroke();
    }
    const a = r.at, seen = r.out[0] * c + r.out[1] * s > -0.15;
    g.beginPath(); g.arc(D * (x0 + sc * across(a[0], a[1])), D * (H - 52 - sc * a[2]), D * 5, 0, 7); g.strokeStyle = '#fff'; g.lineWidth = D * 1.5; g.fillStyle = seen ? '#e76624' : 'rgba(231,102,36,0.15)'; if (!seen) g.setLineDash([D * 2, D * 2]); g.fill(); g.stroke(); g.setLineDash([]);
  };
  let turn = 0.35;
  const draw = () => {
    g.clearRect(0, 0, cv.width, cv.height); view(turn, W * 0.27); view(turn + Math.PI, W * 0.73);
    g.fillStyle = '#9aa3ae'; g.font = D * 12 + 'px system-ui, sans-serif'; g.textAlign = 'center';
    const side = t => { const q = ((t % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI); return q < 0.8 || q > 5.48 ? 'front' : q < 2.35 ? 'left side' : q < 3.93 ? 'back' : 'right side'; };
    g.fillText(side(turn), D * W * 0.27, D * 14); g.fillText(side(turn + Math.PI), D * W * 0.73, D * 14);
    for (let i = 0; i < 80; i++) { g.fillStyle = 'rgb(' + obColor(i / 79).map(Math.round).join(',') + ')'; g.fillRect(D * (W / 2 - 120 + 3 * i), D * (H - 34), D * 3.3, D * 10); }
    g.fillStyle = '#9aa3ae'; [[-120, lo + ' dB or less'], [0, (lo + hi) / 2 + ' dB'], [120, hi + ' dB or more']].forEach(([x, t]) => g.fillText(t, D * (W / 2 + x), D * (H - 8)));
  };
  let last = null;
  cv.onpointerdown = e => { last = e.clientX; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; };
  cv.onpointermove = e => { if (last === null) return; turn -= (e.clientX - last) * 0.012; last = e.clientX; draw(); };
  cv.onpointerup = cv.onpointercancel = () => { last = null; cv.style.cursor = 'grab'; };
  draw();
}
runner('ob-run', async () => {
  const r = await pgCall('worn_antenna', { place: $('ob-p').value, fc_ghz: Number($('ob-f').value) }), names = { belly: 'Belt in front', 'left wrist': 'Left wrist', 'right ear': 'Right ear', 'left ankle': 'Left ankle' }, mid = v => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
  const show = v => v <= -140 ? 'below -140 dB' : v.toFixed(0) + ' dB';
  kpi('ob-kpi', [...r.others.map((q, i) => [show(mid(r.series[i])), names[q].toLowerCase() + ', median while walking']), [show(r.half), 'median over the skin'], [r.points, 'places computed on the skin'], [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  obBody($('ob-c1'), r, Number($('ob-f').value));
  const all = r.series.flat().filter(v => v > -140), colors = ['#338ced', '#e76624', '#00a888'];
  lineChart($('ob-c2'), { xLabel: 'Time (s)', yLabel: 'Channel gain (dB)', unit: 'dB', yRange: [Math.max(-140, Math.min(...all) - 5), Math.max(...all) + 5], directLabels: false, series: r.others.map((q, i) => ({ name: names[q], x: r.t, y: r.series[i].map(v => v <= -140 ? NaN : v), color: colors[i] })) });
});

// 8.0: a mast over real hills of the Moon and Mars
let hmData = null;
const hmLoad = async () => hmData || (hmData = await (await fetch('../data/planet-hills.json')).json());
const hmLines = async () => { $('hm-l').innerHTML = (await hmLoad()).places[$('hm-p').value].lines.map((l, i) => `<option value="${i}">${l.name}</option>`).join(''); };
if ($('hm-p')) { $('hm-p').addEventListener('change', hmLines); hmLines(); }
const hmColor = t => { const c = [[14, 17, 22], [16, 46, 102], [51, 140, 237], [168, 208, 250], [255, 255, 255]], q = Math.max(0, Math.min(0.9999, t)) * 4, i = Math.floor(q); return c[i].map((v, k) => v + (c[i + 1][k] - v) * (q - i)); };
function hmSlice(host, r, mast) {
  const W = 1000, H = 430, D = 2, m = { l: 52, r: 14, t: 12, b: 74 }, lo = -60, hi = 6, x1 = r.x[r.x.length - 1], z0 = r.gz[0] - 0.04 * (r.gz[r.gz.length - 1] - r.gz[0]), z1 = r.gz[r.gz.length - 1];
  host.innerHTML = `<canvas width="${W * D}" height="${H * D}" style="width:100%;height:auto" role="img" aria-label="Level of the wave in a vertical slice over the ground"></canvas>`;
  const cv = host.firstChild, g = cv.getContext('2d'), X = v => D * (m.l + v / x1 * (W - m.l - m.r)), Y = v => D * (H - m.b - (v - z0) / (z1 - z0) * (H - m.t - m.b));
  const nx = r.gx.length, nz = r.gz.length, small = document.createElement('canvas'); small.width = nx; small.height = nz;
  const c = small.getContext('2d'), img = c.createImageData(nx, nz);
  for (let i = 0; i < nx; i++) { let last = null; for (let j = nz - 1; j >= 0; j--) { const v = r.field[j][i]; if (v !== null) last = v; img.data.set([...hmColor(((last === null ? lo : last) - lo) / (hi - lo)), 255], ((nz - 1 - j) * nx + i) * 4); } }   // below the ground: the lowest value above it, hidden by the ground
  c.putImageData(img, 0, 0);
  const dx = r.gx[1] - r.gx[0], dz = r.gz[1] - r.gz[0];
  g.save(); g.beginPath(); g.rect(X(0), Y(z1), X(x1) - X(0), Y(z0) - Y(z1)); g.clip(); g.imageSmoothingQuality = 'high';
  g.fillStyle = '#0e1116'; g.fillRect(X(0), Y(z1), X(x1) - X(0), Y(z0) - Y(z1));
  g.drawImage(small, X(r.gx[0] - dx / 2), Y(r.gz[nz - 1] + dz / 2), X(r.gx[nx - 1] + dx / 2) - X(r.gx[0] - dx / 2), Y(r.gz[0] - dz / 2) - Y(r.gz[nz - 1] + dz / 2));
  g.beginPath(); g.moveTo(X(0), Y(z0)); r.x.forEach((v, i) => g.lineTo(X(v), Y(r.z[i]))); g.lineTo(X(x1), Y(z0)); g.closePath(); g.fillStyle = '#4a4f57'; g.fill(); g.strokeStyle = '#aab1bb'; g.lineWidth = D * 1.2; g.stroke(); g.restore();
  g.strokeStyle = '#e76624'; g.lineWidth = D * 2.5; g.beginPath(); g.moveTo(X(0) + D * 1.5, Y(r.z[0])); g.lineTo(X(0) + D * 1.5, Math.min(Y(r.z[0] + mast), Y(r.z[0]) - 8 * D)); g.stroke();
  g.fillStyle = '#e76624'; g.beginPath(); g.arc(X(0) + D * 2, Math.min(Y(r.z[0] + mast), Y(r.z[0]) - 8 * D), D * 4.5, 0, 7); g.fill();
  g.fillStyle = '#9aa3ae'; g.font = D * 12 + 'px system-ui, sans-serif'; g.textAlign = 'center';
  for (let v = 0; v <= x1 + 1; v += 500) g.fillText(v ? (v / 1000) + ' km' : '0', Math.min(X(v), X(x1) - D * 14), D * (H - m.b + 17));
  const span = z1 - z0, st = [5, 10, 20, 50, 100, 200, 500].find(q => span / q <= 6) || 500; g.textAlign = 'right';
  for (let v = Math.ceil(z0 / st) * st; v <= z1; v += st) g.fillText(v + ' m', X(0) - D * 6, Y(v) + D * 4);
  g.textAlign = 'center';
  for (let i = 0; i < 90; i++) { g.fillStyle = 'rgb(' + hmColor(i / 89).map(Math.round).join(',') + ')'; g.fillRect(D * (W / 2 - 135 + 3 * i), D * (H - 36), D * 3.3, D * 10); }
  g.fillStyle = '#9aa3ae'; [[-135, lo + ' dB or less'], [135 - 270 * hi / (hi - lo), '0 dB, as in free space']].forEach(([x, t]) => g.fillText(t, D * (W / 2 + x), D * (H - 9)));
}
runner('hm-run', async () => {
  const s = (await hmLoad()).places[$('hm-p').value], l = s.lines[$('hm-l').value], mast = Number($('hm-h').value);
  const r = await pgCall('planet_hills', { world: s.world, dz: l.dz, step: s.step, base: s.base, iron: s.iron, fc_ghz: Number($('hm-f').value), mast });
  const at = d => { const i = r.r.findIndex(v => v >= d); const v = r.level[i < 0 ? r.r.length - 1 : i]; return v < -70 ? 'below -70 dB' : v.toFixed(0) + ' dB'; };
  kpi('hm-kpi', [[r.seen + ' %', 'of the way sees the antenna'], [at(1000), 'against free space at 1 km'], [at(2900), 'at 2.9 km'], [r.good + ' %', 'of the way gets more than -110 dBm from 1 W'], [r.good_formula + ' %', 'of the way by the formula'],
    [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  hmSlice($('hm-c1'), r, mast);
  lineChart($('hm-c2'), { xLabel: 'Distance (m)', yLabel: 'Level against free space (dB)', unit: 'dB', yRange: [Math.max(-70, Math.min(...r.level) - 5), 12], directLabels: false, series: [{ name: 'The wave', x: r.r, y: r.level.map(v => Math.max(-70, v)), color: '#338ced' }, { name: 'ITU-R P.526', x: r.r, y: r.formula.map(v => Math.max(-70, v)), dash: true, color: '#fbb315' }] });
  const share = v => { const p = v.map((q, i) => 30 + q - 20 * Math.log10(4 * Math.PI * r.r[i] / 299.792458 * 1000 * Number($('hm-f').value))).sort((a, b) => b - a); const on = p.map((q, i) => [q, 100 * (i + 1) / p.length]).filter(([q]) => q >= -140 && q <= -40); return { x: on.map(q => q[0]), y: on.map(q => q[1]) }; };
  lineChart($('hm-c3'), { xLabel: 'Received power from 1 W (dBm)', yLabel: 'Share of the way with at least this power (%)', unit: '%', xRange: [-140, -40], yRange: [0, 102], directLabels: false, series: [{ name: 'The wave', ...share(r.level), color: '#338ced' }, { name: 'ITU-R P.526', ...share(r.formula), dash: true, color: '#fbb315' }] });
});

// 8.0: a relay satellite over the hills around a lander
function lrView(host, r) {
  const W = 1000, H = 330, m = { l: 40, r: 10, t: 10, b: 44 }, y0 = Math.min(-5, Math.min(...r.top) - 1.5), y1 = Math.min(90, Math.max(30, r.highest + 6)), X = v => +(m.l + ((v + 180) % 360) / 360 * (W - m.l - m.r)).toFixed(1), Y = v => +(H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b)).toFixed(1);
  const text = (x, y, t, a) => `<text x="${x}" y="${y}" text-anchor="${a || 'middle'}" class="tick">${t}</text>`, n = r.top.length, hill = [];
  for (let i = 0; i <= n; i++) hill.push([m.l + i / n * (W - m.l - m.r), Y(r.top[(i + n / 2) % n])]);                             // from south over west, north and east to south
  const track = on => { let d = '', pen = false, last = 0; r.up.forEach((u, i) => { const x = X(r.az[i]); if (u < y0 || !!r.seen[i] !== on) { pen = false; return; } d += (pen && Math.abs(x - last) < 200 ? 'L' : 'M') + x + ' ' + Y(u); pen = true; last = x; }); return d; };
  const stars = Array.from({ length: 90 }, (_, i) => i + 1).map(i => `<circle cx="${m.l + (i * 379.1) % (W - m.l - m.r)}" cy="${m.t + (i * 97.7) % (H - m.t - m.b)}" r="${i % 7 ? 0.7 : 1.2}" fill="#fff" fill-opacity="0.45"/>`).join('');
  const step = y1 > 60 ? 30 : 10; let ticks = ''; for (let v = 0; v <= y1; v += step) ticks += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#ffffff" stroke-opacity="${v ? 0.08 : 0.22}"/>` + text(m.l - 7, Y(v) + 4, v + '°', 'end');
  const marks = r.hours.map((h, i) => [h, i]).filter(([h, i]) => h % 6 < 1e-6 && r.seen[i]).map(([h, i]) => `<circle cx="${X(r.az[i])}" cy="${Y(r.up[i])}" r="3.6" fill="#e76624" stroke="#fff" stroke-width="1"/>` + text(X(r.az[i]), Y(r.up[i]) - 9, h + ' h')).join('');
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="The view from the lander all around, with the hills and the track of the satellite"><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="#05070a"/>${stars}${ticks}<path d="${track(false)}" fill="none" stroke="#e76624" stroke-opacity="0.35" stroke-width="1.5" stroke-dasharray="3 4"/>`
    + `<path d="M${m.l} ${H - m.b}${hill.map(([x, y]) => 'L' + x.toFixed(1) + ' ' + y).join('')}L${W - m.r} ${H - m.b}Z" fill="#4a4f57" stroke="#aab1bb" stroke-width="1.2"/><path d="${track(true)}" fill="none" stroke="#e76624" stroke-width="2.4"/>${marks}`
    + ['South', 'West', 'North', 'East', 'South'].map((t, i) => text(i === 0 ? m.l + 16 : i === 4 ? W - m.r - 18 : m.l + i / 4 * (W - m.l - m.r), H - m.b + 18, t)).join('') + text(m.l, H - 6, 'Dashed: hidden behind the hills', 'start') + '</svg>';
}
runner('lr-run', async () => {
  const s = (await hmLoad()).landers[$('lr-p').value], r = await pgCall('relay_view', { place: s, orbit: $('lr-o').value, fc_ghz: Number($('lr-f').value) });
  kpi('lr-kpi', [[r.share + ' %', 'of the time in view'], [r.gap + ' h', 'longest gap'], [r.highest + '°', 'highest above the horizon'], [r.delay[0] + ' to ' + r.delay[1] + ' ms', 'one-way delay in view'], ['± ' + r.doppler + ' kHz', 'largest Doppler shift'], [r.period + ' h', 'for one orbit'],
    [(r.ms / 1000).toFixed(1) + ' s', 'computed in your browser'], ['v' + r.version, 'Propagon']]);
  lrView($('lr-c1'), r);
  const hill = r.az.map(a => { const n = r.top.length, q = a / 360 * n, i = Math.floor(q) % n; return r.top[i] + (r.top[(i + 1) % n] - r.top[i]) * (q - Math.floor(q)); });
  lineChart($('lr-c2'), { xLabel: 'Time (hours)', yLabel: 'Angle above the horizon (degrees)', unit: '°', yRange: [-20, Math.max(30, r.highest + 5)], directLabels: false, series: [{ name: 'Satellite', x: r.hours, y: r.up.map(v => v < -20 ? NaN : v), color: '#e76624' }, { name: 'Hills in its direction', x: r.hours, y: hill, color: '#9aa3ae' }] });
  lineChart($('lr-c3'), { xLabel: 'Time (hours)', yLabel: 'Level against free space (dB)', unit: 'dB', xRange: [0, 48], yRange: [-12, 8], directLabels: false, series: [{ name: 'Level while in view', x: r.hours, y: r.level.map(v => v === null ? NaN : v), color: '#338ced' }] });
});
runner('rd-run', async () => {
  const r = await pgCall('radar_targets', { target: $('rd-t').value, fc_ghz: Number($('rd-f').value), speed_kmh: num('rd-s'), max_depth: Number($('rd-d').value) });
  kpi('rd-kpi', [[r.peak_rcs + ' dBsm', 'largest cross section'], [r.median_rcs + ' dBsm', 'median over angles'], [r.n_echo, 'echoes'],
    [r.total_db === null ? 'none' : r.total_db + ' dB', 'total echo gain'], [r.near_field === 'True' ? 'near field' : 'far field', 'model used'],
    [r.far_km > 0 ? r.far_km + ' km' : 'n/a', 'far field starts at'], [r.v_max_dop + ' Hz', 'largest possible Doppler'], [r.ms_echo + ' ms', 'echoes'], ['v' + r.version, 'Propagon']]);
  const same = r.vv.every((v, i) => Math.abs(v - r.hh[i]) < 0.1);
  const series = [{ name: same ? 'VV and HH (the same here)' : 'VV', x: r.az, y: r.vv }];
  if (!same) series.push({ name: 'HH', x: r.az, y: r.hh, dash: true, color: '#e76624' });
  lineChart($('rd-c1'), { xLabel: 'Aspect angle (degrees, 0 = seen from the front)', yLabel: 'RCS (dBsm)', unit: 'dBsm', xRange: [0, 360], directLabels: false, series });
  const top = Math.max(...r.pw), bins = [[0, 10, '#ffffff'], [10, 20, '#fbb315'], [20, 30, '#338ced'], [30, 999, '#5f6b7a']];
  const pad = (a, f) => { const lo = Math.min(...a), hi = Math.max(...a), d = Math.max(hi - lo, f); return [lo - 0.1 * d, hi + 0.1 * d]; };
  lineChart($('rd-c2'), { xLabel: 'Doppler shift (Hz)', yLabel: 'Range (m)', unit: 'm', xRange: pad(r.dop, 50), yRange: pad(r.rng, 2), directLabels: false, series: bins.map(([a, b, c]) => {
    const i = r.pw.map((p, k) => k).filter(k => top - r.pw[k] >= a && top - r.pw[k] < b);
    return { name: (b > 100 ? 'more than ' + a : a + ' to ' + b) + ' dB below the strongest (' + i.length + ')', x: i.map(k => r.dop[k]), y: i.map(k => r.rng[k]), scatter: true, color: c };
  }).filter(s => s.x.length) });
});

let gdData = null;
runner('gd-run', async () => {
  if (!gdData) gdData = await (await fetch('../data/gradients-demo.json')).json();
  const d = gdData, param = $('gd-p').value, which = $('gd-m').value;
  const r = await pgCall('gradients_check', { param });
  const ref = d.check[param], n = ref.length, idx = Array.from({ length: n }, (_, i) => i + 1);
  const scale = Math.max(...ref.map(Math.abs)), err = Math.max(...ref.map((v, i) => Math.abs(v - r.fd[i]))) / scale;
  const last = d.steps[d.steps.length - 1], first = d.steps[0];
  const unit = { tx_z: 'dB/m', rx_x: 'dB/m', eps_r: 'dB per unit', sigma: 'dB per S/m' }[param];
  kpi('gd-kpi', [[first.coverage.toFixed(1) + ' %', 'coverage at the start'], [last.coverage.toFixed(1) + ' %', 'after 30 gradient steps'],
    [last.bearing.map(v => v.toFixed(0) + '°').join(', '), 'bearings found'], [last.downtilt.map(v => v.toFixed(0) + '°').join(', '), 'downtilts found'],
    [err < 1e-3 ? err.toExponential(1) : (100 * err).toFixed(2) + ' %', 'largest difference, browser vs PyTorch'], [r.ms + ' ms', 'live check'], ['v' + r.version, 'Propagon']]);
  const sites = { x: d.sites.map(s => s[0]), y: d.sites.map(s => s[1]), name: 'sites (43 dBm, 4 by 4 panels)' };
  heatmap($('gd-c1'), { z: d.maps[which], x: d.x, y: d.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dBm', polys: d.polys, points: sites,
    nullLabel: 'inside a building or no path', height: 400 });
  lineChart($('gd-c2'), { xLabel: 'Receiver', yLabel: 'd(path gain)/d(parameter) (' + unit + ')', unit, series: [
    { name: 'PyTorch gradient', x: idx, y: ref, markers: true },
    { name: 'browser, finite difference', x: idx, y: r.fd, markers: true, dash: true, color: '#e76624' }] });
  const st = d.steps.map(s => s.step);
  lineChart($('gd-c3'), { xLabel: 'Gradient step', yLabel: 'Coverage (%)', unit: '%', series: [{ name: 'coverage above -85 dBm', x: st, y: d.steps.map(s => s.coverage) }] });
  lineChart($('gd-c4'), { xLabel: 'Gradient step', yLabel: 'Angle (degrees)', unit: '°', series: [
    { name: 'bearing, site 1', x: st, y: d.steps.map(s => s.bearing[0]), color: '#338ced' }, { name: 'bearing, site 2', x: st, y: d.steps.map(s => s.bearing[1]), color: '#e76624' },
    { name: 'downtilt, site 1', x: st, y: d.steps.map(s => s.downtilt[0]), dash: true, color: '#338ced' }, { name: 'downtilt, site 2', x: st, y: d.steps.map(s => s.downtilt[1]), dash: true, color: '#e76624' }] });
});

runner('rp-run', async () => {
  const r = await pgCall('radio_maps', { beams: Number($('rp-b').value), fc_ghz: Number($('rp-f').value), cell: num('rp-g'), users: num('rp-u'), min_sinr: num('rp-lo'), max_sinr: num('rp-hi'), max_dist: num('rp-d') });
  kpi('rp-kpi', [[r.points, 'street points'], [r.n_beams, 'beams per site'], [r.cov + ' %', 'above -90 dBm, sweep'], [r.cov_single + ' %', 'above -90 dBm, one element'],
    [r.sinr_med + ' dB', 'median SINR'], [r.users ? r.users.x.length : 0, 'users drawn'], [r.ms_map + ' ms', 'street map'], ['v' + r.version, 'Propagon']]);
  const sitePts = { x: r.sites.map(s => s[0]), y: r.sites.map(s => s[1]), name: 'sites (43 dBm, 4 by 8 panels)' };
  const opts = { x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', polys: r.polys, nullLabel: 'inside a building or no path', height: 400 };
  heatmap($('rp-c1'), Object.assign({ z: r.rss, unit: 'dBm', points: r.users ? { x: r.users.x, y: r.users.y, name: 'drawn users' } : sitePts }, opts));
  // one beam per site: show the serving site; a sweep: show the serving beam
  const sweep = r.n_beams > 1, K = sweep ? r.n_beams : 2;
  const z2 = r.beam.map(row => row.map(v => v == null ? null : (sweep ? v % r.n_beams : Math.floor(v / r.n_beams))));
  const pal = [], cats = [];
  for (let k = 0; k < K; k++) {
    const t = K > 1 ? k / (K - 1) : 0;
    const h = (210 - 200 * t) / 60, x = 1 - Math.abs(h % 2 - 1), c = [[1, x, 0], [x, 1, 0], [0, 1, x], [0, x, 1], [x, 0, 1], [1, 0, x]][Math.floor(h) % 6];
    pal.push(sweep ? c.map(v => Math.round(60 + 180 * v)) : [[51, 140, 237], [251, 179, 21]][k]);
    cats.push(sweep ? 'beam ' + (k + 1) : 'site ' + (k + 1));
  }
  heatmap($('rp-c2'), Object.assign({ z: z2, lo: 0, hi: K - 1, palette: pal, categories: cats, points: sitePts }, opts));
  lineChart($('rp-c3'), { xLabel: 'Received power (dBm)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: r.n_beams + ' beams', x: r.cdf.x, y: r.cdf.y }, { name: 'one element', x: r.cdf_single.x, y: r.cdf_single.y, dash: true, color: '#e76624' }] });
  heatmap($('rp-c4'), { z: r.wall.g, x: r.wall.u, y: r.wall.z, xLabel: 'Along the facade (m)', yLabel: 'Height (m)', unit: 'dBm', nullLabel: 'no path', height: 260 });
});

// Benchmarks: the data files of a task are fetched on its first run only
const bnFiles = {};
const BN_SCORE = { 'beam-spatial': 'share of cases where the best beam was found', 'beam-temporal': 'share of cases where the best beam was found',
  'csi-prediction': 'mean squared error against the channel power (NMSE)', 'positioning': 'error that 90 % of the devices stay under', 'measured-rss': 'RMS error above the noise floor' };
async function bnLoad(task, split) {
  const py = await window.propagonRuntime();
  const need = [`${task}_${split}.npz`];
  if (task !== 'csi-prediction') need.push(`${task}_train.npz`);
  await Promise.all(need.map(f => bnFiles[f] = bnFiles[f] || (async () => {
    const r = await fetch(new URL('../data/benchmarks/' + (f.startsWith('beam') ? 'v2/' : 'v1/') + f, document.baseURI));
    if (!r.ok) { delete bnFiles[f]; throw new Error('could not download ' + f); }
    const b = new Uint8Array(await r.arrayBuffer());
    py.FS.mkdirTree('/home/pyodide/bench');
    py.FS.writeFile('/home/pyodide/bench/' + f, b);
  })()));
}
runner('bn-run', async () => {
  const task = $('bn-task').value, split = $('bn-split').value;
  await bnLoad(task, split);
  const r = await pgCall('benchmark', { task, split, share: num('bn-share') });
  const best = r.rows[0];
  kpi('bn-kpi', [[best.value + ' ' + r.unit, 'best score: ' + best.title], [r.n_test.toLocaleString('en-US'), 'test samples'],
    [r.n_train ? r.n_train.toLocaleString('en-US') : 'none', 'training samples used'], [r.rows.reduce((a, x) => a + x.seconds, 0).toFixed(1) + ' s', 'run time']]);
  $('bn-tab').innerHTML = `<p style="color:var(--mute);margin:0 0 12px">${r.question} Score: ${BN_SCORE[task]}, ${r.higher ? 'higher' : 'lower'} is better.</p>` +
    '<div class="status" style="overflow-x:auto"><table><thead><tr><th>#</th><th>Method</th><th>Score here</th><th>Leaderboard</th><th>Time</th></tr></thead><tbody>' +
    r.rows.map((x, i) => `<tr><td>${i + 1}</td><td>${x.title}</td><td><b>${x.value}</b> ${r.unit}<br><small style="color:var(--mute);white-space:nowrap">${x.ci[0].toFixed(1)} to ${x.ci[1].toFixed(1)}</small></td><td>${x.published ?? ''}</td><td style="white-space:nowrap">${x.seconds} s</td></tr>`).join('') + '</tbody></table></div>';
  const C = ['#9aa3ae', '#e76624', '#00a888', '#338ced'];
  const all = r.curves.flatMap(c => [c.x[1], c.x[97]]), hi = Math.max(...all);
  lineChart($('bn-c1'), { xLabel: r.xlabel, yLabel: 'Share of samples', yRange: [0, 1.02], xRange: [Math.min(...all), hi], directLabels: false,
    series: r.curves.map((c, i) => ({ name: c.name, x: c.x.slice(1).filter(v => v <= hi), y: r.y.slice(1), color: C[(i + 4 - r.curves.length) % 4] })) });
});

{ const m = new URLSearchParams(location.search).get('model');     // demos/?model=<id>#modelhub picks the model
  if (m && $('mh-id') && [...$('mh-id').options].some(o => o.value === m)) $('mh-id').value = m; }

// v4.0: the browser repeats Propagon's part of the four-tool comparison and compares it block by block
let xtData = null;
const xtLoad = async () => xtData || (xtData = await (await fetch('../data/cross-tool.json')).json());
$('xt-l').addEventListener('change', async () => {
  const snr = (await xtLoad()).links[$('xt-l').value].snr_db;
  $('xt-s').innerHTML = snr.map((s, i) => `<option${i === Math.floor(snr.length / 2) ? ' selected' : ''}>${s}</option>`).join('');
});
runner('xt-run', async () => {
  const d = await xtLoad(), link = Number($('xt-l').value), snr = num('xt-s'), decoder = $('xt-d').value;
  const R = d.links[link].results, at = d.links[link].snr_db.indexOf(snr);
  const r = await pgCall('cross_tool', { link, snr, decoder, per_user: Number($('xt-n').value) });
  const [suffix, kind] = { ok: ['', 'layered'], okfl: ['_flooding', 'flooding'], okms: ['_min_sum', 'min-sum'] }[decoder];
  const users = r.los.length, per = r.per_user, n = r.blocks.length, here = Array(users * per).fill(null);
  r.blocks.forEach((b, i) => { here[b] = r.ok[i]; });
  const bits = hex => [...hex].flatMap(h => [8, 4, 2, 1].map(b => (parseInt(h, 16) & b ? 1 : 0)));     // one bit per block, 1 = received
  const tools = [['propagon', 'Propagon on GitHub', 'blocks' + suffix], ['sionna', 'Sionna', 'blocks'], ['matlab', 'MATLAB', 'blocks'], ['neoradium', 'NeoRadium', 'blocks']].map(([id, name, key]) => {
    const got = bits(R[id][key][at]);
    return { id, name, got, same: r.blocks.filter((b, i) => got[b] === r.ok[i]).length, received: r.blocks.filter(b => got[b]).length,
      equal: R[id].coded_bits_sha256 === r.sha, decoder: id === 'propagon' ? kind : id === 'neoradium' ? 'min-sum' : 'flooding' };
  });
  const T = Object.fromEntries(tools.map(t => [t.id, t])), received = r.ok.reduce((a, b) => a + b, 0);
  kpi('xt-kpi', [...tools.map(t => [`${t.same} of ${n}`, 'same as ' + t.name]), [T.sionna.equal && T.matlab.equal ? 'identical' : 'different', 'coded bits here, in Sionna and in MATLAB'],
    [r.seconds.reduce((a, b) => a + b, 0).toFixed(1) + ' s', 'in your browser'], ['v' + r.version, 'Propagon']]);
  const kinds = [{ name: 'lost', color: '#414954' }, { name: 'received', color: '#338ced' }, { name: 'received only in your browser', color: '#e76624', mark: 'dot' }, { name: 'received only in the other tool', color: '#00a888', mark: 'ring' }];
  $('xt-lg').innerHTML = tileLegend(kinds);
  const word = v => (v == null ? 'not sent here' : v ? 'received' : 'lost'), row = (a, u) => a.slice(u * per, (u + 1) * per), sum = a => a.reduce((x, y) => x + (y || 0), 0);
  const map = (id, name, got) => tileMap($(id), { title: `Blocks received and lost: ${name}`, kinds, colLabel: 'Block', split: { after: sum(r.los), names: ['Users in view', 'Users out of view'] },
    z: r.los.map((_, u) => row(here, u).map((h, c) => (h == null || !got ? h : h === got[u * per + c] ? h : h ? 2 : 3))),
    tip: (u, c) => `<b>User ${u + 1}, block ${c + 1}</b><div>Your browser: ${word(here[u * per + c])}</div>` + (got ? `<div>${name}: ${word(got[u * per + c])}</div>` : ''),
    table: got ? { cols: ['User', 'Your browser', name, 'Different'], rows: r.los.map((_, u) => { const a = row(here, u), b = row(got, u).filter((_, c) => a[c] != null), h = a.filter(v => v != null); return [u + 1, sum(h), sum(b), h.filter((v, c) => v !== b[c]).length]; }) }
      : { cols: ['User', 'In view', 'Blocks sent', 'Received'], rows: r.los.map((l, u) => [u + 1, l ? 'yes' : 'no', row(here, u).filter(v => v != null).length, sum(row(here, u))]) } });
  map('xt-c1', 'your browser', null); map('xt-c2', 'Sionna', T.sionna.got); map('xt-c3', 'MATLAB', T.matlab.got); map('xt-c4', 'NeoRadium', T.neoradium.got);
  const x = d.links[link].snr_db, pad = 0.04 * (x[x.length - 1] - x[0]), P = R.propagon;
  lineChart($('xt-c5'), { title: 'Block error rate over SNR', yLog: true, yRange: [0.002, 1], xRange: [x[0] - pad, x[x.length - 1] + pad], xLabel: 'SNR per receive antenna (dB)', yLabel: 'Block error rate', series: [
    ['Propagon, layered', P.bler, '#338ced'], ['Propagon, flooding', P.bler_flooding, '#e76624'], ['Propagon, min-sum', P.bler_min_sum, '#00a888'],
    ['Sionna', R.sionna.bler, '#e76624', 'ring'], ['MATLAB', R.matlab.bler, '#e76624', 'square'], ['NeoRadium', R.neoradium.bler, '#00a888', 'triangle'],
    ['your browser', x.map((_, i) => (i === at ? 1 - received / n : null)), '#ffffff', 'halo']
  ].map(([name, y, color, shape]) => ({ name, x, raw: y.map(v => (v == null ? NaN : v)), y: y.map(v => (v > 0 ? v : NaN)), color, shape, scatter: !!shape })) });
  $('xt-tb').innerHTML = '<table><thead><tr><th>Tool</th><th>Decoder</th><th>Received</th><th>Same as here</th><th>Same bits</th></tr></thead><tbody>' +
    `<tr><td>Your browser</td><td>${kind}</td><td>${received}</td><td></td><td></td></tr>` +
    tools.map(t => `<tr><td>${t.name}</td><td>${t.decoder}</td><td>${t.received}</td><td>${t.same}</td><td>${t.equal ? 'yes' : 'no'}</td></tr>`).join('') + '</tbody></table>' +
    `<p>Numbers are blocks out of ${n}. The last column compares a fingerprint (SHA-256) of the first four coded blocks, here ${r.sha.slice(0, 8)}…</p><p>Published run of ${d.date}: ` +
    ['propagon', 'sionna', 'matlab', 'neoradium'].map(t => d.tools[t].name + ' ' + d.tools[t].version).join(', ') + '.</p>';
});

// ---- 7.0: a phone in a ring of probe antennas, and the quality of a test signal ----
runner('oc-run', async () => {
  const r = await pgCall('test_chamber', { model: $('oc-m').value, mhz: Number($('oc-f').value), probes: Number($('oc-n').value) });
  kpi('oc-kpi', [[r.passed ? 'yes' : 'no', 'within the limits of TS 38.151'], [r.worst.toFixed(2), 'largest error against the standard'], [r.street_error.toFixed(2), 'largest error against the street'],
    [2 * r.angles.length, 'signals from the channel emulator'], ['v' + r.version, 'Propagon']]);
  const S = 340, c = S / 2, R = 128, top = Math.max(...r.power), at = (a, d) => [c + d * Math.cos(a * Math.PI / 180), c - d * Math.sin(a * Math.PI / 180)].map(v => v.toFixed(1));
  const [tx, ty] = at(r.travel, 52);
  $('oc-c1').innerHTML = `<svg viewBox="0 0 ${S} ${S}" class="chart" role="img" aria-label="Ring of ${r.angles.length} probe antennas around a phone; the size of a dot is the power it sends" style="max-width:${S}px;display:block;margin:auto">
    <defs><marker id="oc-ar" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#e76624"/></marker></defs>
    <circle cx="${c}" cy="${c}" r="${R}" fill="none" stroke="#5f6b7a" stroke-dasharray="3 5"/><circle cx="${c}" cy="${c}" r="26" fill="none" stroke="#9aa3ae"/>
    <rect x="${c - 7}" y="${c - 13}" width="14" height="26" rx="3" fill="#ffffff"/>
    <line x1="${at(r.travel, 28)[0]}" y1="${at(r.travel, 28)[1]}" x2="${tx}" y2="${ty}" stroke="#e76624" stroke-width="2" marker-end="url(#oc-ar)"/>` +
    r.angles.map((a, i) => { const [x, y] = at(a, R); return `<circle cx="${x}" cy="${y}" r="${(3 + 17 * Math.sqrt(r.power[i] / top)).toFixed(1)}" fill="#338ced" fill-opacity="0.85"><title>${a} degrees: ${(100 * r.power[i]).toFixed(1)} % of the power</title></circle>`; }).join('') +
    `</svg><p class="tick" style="text-align:center">Arrow: the way the phone seems to move. Small circle: 20 cm.</p>`;
  const [x, low, high] = r.limits;
  lineChart($('oc-c2'), { title: 'Correlation between two places on a circle of 20 cm', xLabel: 'Angle between the two places (degrees)', yLabel: 'Correlation', xRange: [0, 360], yRange: [0, 1.05], directLabels: false,
    areas: [{ x: [...x, ...[...x].reverse()], y: [...high, ...[...low].reverse()], color: '#00a888', name: 'allowed' }],
    series: [{ name: 'in the ring', x: r.along, y: r.ring, color: '#338ced' }, { name: 'in the street', x: r.along, y: r.street, color: '#ffffff', dash: true }] });
});

runner('sq-run', async () => {
  const r = await pgCall('signal_quality', { model: $('sq-m').value, snr_db: num('sq-s'), backoff_db: Number($('sq-b').value), offset_hz: num('sq-o') });
  kpi('sq-kpi', [[r.evm + ' %', 'EVM'], [r.limit + ' %', 'limit for ' + r.scheme.toUpperCase()], [r.passed ? 'passed' : 'failed', 'test'], [r.offset + ' Hz', 'oscillator error found'],
    [r.ms + ' ms', 'measured in your browser'], ['v' + r.version, 'Propagon']]);
  const S = 340, m = 1.35, p = v => ((v + m) / (2 * m) * S).toFixed(1), k = { qpsk: 1, '16qam': 2, '64qam': 4, '256qam': 8 }[r.scheme], a = Math.sqrt(1.5 / (4 * k * k - 1));
  const grid = Array.from({ length: 2 * k }, (_, i) => (2 * i + 1 - 2 * k) * a);
  $('sq-c1').innerHTML = `<svg viewBox="0 0 ${S} ${S}" class="chart" role="img" aria-label="Constellation of ${r.re.length} received points" style="max-width:${S}px;display:block;margin:auto">` +
    r.re.map((v, i) => `<circle cx="${p(v)}" cy="${p(-r.im[i])}" r="1.6" fill="#338ced" fill-opacity="0.75"/>`).join('') +
    grid.flatMap(u => grid.map(v => `<path d="M${p(u) - 3} ${p(v)}h6M${p(u)} ${p(v) - 3}v6" stroke="#e76624" stroke-width="1"/>`)).join('') + '</svg><p class="tick" style="text-align:center">Orange: where the points belong.</p>';
  lineChart($('sq-c2'), { title: 'Spectrum of the test signal', xLabel: 'Frequency from the carrier (MHz)', yLabel: 'Power density (dB)', unit: 'dB', yRange: [-45, 5], directLabels: false,
    series: [{ name: 'measured', x: r.f, y: r.psd, color: '#338ced' }, { name: 'before the amplifier', x: r.f, y: r.clean, color: '#ffffff', dash: true }] });
});
