// What differs between the iPhone app, the Android app and the browser.
const cap = () => window.Capacitor;
export const native = () => !!(cap() && cap().isNativePlatform && cap().isNativePlatform());
export const platform = () => (cap() ? cap().getPlatform() : 'web');
/** Which look to wear: the iPhone's, or Material on everything else that is not made by Apple. */
export const look = () => (native() ? platform() : /iPhone|iPad|Macintosh/.test(navigator.userAgent) ? 'ios' : 'android');
const plugin = name => cap().Plugins[name];

export async function location() {
  if (native()) {
    const p = await plugin('Geolocation').getCurrentPosition({ enableHighAccuracy: true, timeout: 15000 })
      .catch(() => { throw new Error('Location is off for Propagon. Turn it on in the phone settings, or enter coordinates.'); });
    return { lat: p.coords.latitude, lon: p.coords.longitude };
  }
  if (!navigator.geolocation) throw new Error('This browser cannot tell where you are. Enter coordinates instead.');
  return new Promise((ok, no) => navigator.geolocation.getCurrentPosition(
    p => ok({ lat: p.coords.latitude, lon: p.coords.longitude }),
    () => no(new Error('Location is off for this page. Allow it in the browser settings, or enter coordinates.')),
    { enableHighAccuracy: true, timeout: 15000 }));
}

const b64ToBytes = b => Uint8Array.from(atob(b), c => c.charCodeAt(0));
export const textToB64 = t => { let s = ''; new TextEncoder().encode(t).forEach(b => { s += String.fromCharCode(b); }); return btoa(s); };

/** Opens the share sheet with one file (base64). Returns false when the user closes it. */
export async function shareFile(name, data, type) {
  const closed = e => /cancel|abort/i.test(`${e.name} ${e.message}`);
  if (native()) {
    const { uri } = await plugin('Filesystem').writeFile({ path: name, data, directory: 'CACHE' });
    try { await plugin('Share').share({ title: name, files: [uri] }); return true; } catch (e) { if (closed(e)) return false; throw e; }
  }
  const file = new File([b64ToBytes(data)], name, { type });
  if (matchMedia('(pointer: coarse)').matches && navigator.canShare && navigator.canShare({ files: [file] })) {
    try { await navigator.share({ files: [file] }); return true; } catch (e) { if (closed(e)) return false; }   // else: download below
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file); a.download = name; document.body.append(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  return true;
}

export function tap() { if (native()) plugin('Haptics')?.impact({ style: 'LIGHT' }).catch(() => {}); }

/** The faint click of a control that moved one step. */
export function tick() { if (native()) plugin('Haptics')?.selectionChanged().catch(() => {}); }

/** Android back button: `f` returns true when it closed something. */
export function onBack(f) {
  if (native() && platform() === 'android') plugin('App').addListener('backButton', () => { if (!f()) plugin('App').exitApp(); });
}
