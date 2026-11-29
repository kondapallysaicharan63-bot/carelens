// Inline SVG icons (24x24, stroke = currentColor). Built with the DOM so no inline style or markup string is needed (CSP-safe).
const NS = 'http://www.w3.org/2000/svg';

export type IconName = 'logo' | 'face' | 'finger' | 'sound' | 'walk' | 'hand' | 'room' | 'moon' | 'camera' | 'grid' | 'theme' | 'check' | 'alert' | 'dot' | 'download' | 'details' | 'lock' | 'chevron';

const PATHS: Record<IconName, string[]> = {
  logo: ['M12 21s-7.5-4.6-9.3-9.2C1.5 8.4 3.4 5 6.8 5c2 0 3.5 1.1 5.2 3 1.7-1.9 3.2-3 5.2-3 3.4 0 5.3 3.4 4.1 6.8C19.5 16.4 12 21 12 21z', 'M3.5 12.5h4l1.6-3 2.4 6 2-4.5 1.2 1.5h5.8'],
  face: ['M12 3c-3.9 0-6.5 3-6.5 7.2 0 4.4 2.6 8.3 6.5 10.8 3.9-2.5 6.5-6.4 6.5-10.8C18.5 6 15.9 3 12 3z', 'M9 10.5h.01M15 10.5h.01', 'M9.5 14.5c.7.7 1.5 1 2.5 1s1.8-.3 2.5-1'],
  finger: ['M9 11V5.5a1.5 1.5 0 0 1 3 0V10', 'M12 9.5a1.5 1.5 0 0 1 3 0V11', 'M15 10.5a1.5 1.5 0 0 1 3 0V15a6 6 0 0 1-6 6h-.5a6 6 0 0 1-4.6-2.2L4 15.2a1.6 1.6 0 0 1 2.4-2L9 15.5V11'],
  sound: ['M4 12v0M8 8v8M12 4v16M16 8v8M20 12v0'],
  walk: ['M13 4.5a1.5 1.5 0 1 1 0 .01', 'M9 21l2-6 3 1.5V21', 'M11 15l-1.5-5.5L12.5 8l2.5 3 3 .5', 'M9.5 9.5L7 11.5'],
  hand: ['M7 12.5V7a1.5 1.5 0 0 1 3 0v4', 'M10 10.5V5.5a1.5 1.5 0 0 1 3 0V11', 'M13 11V7a1.5 1.5 0 0 1 3 0v6', 'M16 12.5a1.5 1.5 0 0 1 3 0V15c0 3.3-2.7 6-6 6h-1a6 6 0 0 1-5-2.7L4.5 14a1.5 1.5 0 0 1 2.4-1.8L7 12.5'],
  room: ['M3 11l9-7 9 7', 'M5.5 9.5V20h13V9.5', 'M10 20v-5.5h4V20'],
  moon: ['M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z'],
  camera: ['M3.5 8.5A1.5 1.5 0 0 1 5 7h2.2l1.3-2h7l1.3 2H19a1.5 1.5 0 0 1 1.5 1.5V18A1.5 1.5 0 0 1 19 19.5H5A1.5 1.5 0 0 1 3.5 18z', 'M12 16.5a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4z'],
  grid: ['M4 4h6.5v6.5H4zM13.5 4H20v6.5h-6.5zM4 13.5h6.5V20H4zM13.5 13.5H20V20h-6.5z'],
  theme: ['M12 3a9 9 0 1 0 0 18z'],
  check: ['M5 12.5l4.5 4.5L19 7.5'],
  alert: ['M12 8v5M12 16.5v.01', 'M10.3 4.2L2.8 17.5A2 2 0 0 0 4.5 20.5h15a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0z'],
  dot: ['M12 12.5a.5.5 0 1 0 0-1 .5.5 0 0 0 0 1z'],
  download: ['M12 4v11M7.5 11l4.5 4.5 4.5-4.5', 'M5 19.5h14'],
  details: ['M4 6h16M4 12h16M4 18h10'],
  lock: ['M6.5 11h11v9h-11z', 'M8.5 11V8a3.5 3.5 0 0 1 7 0v3'],
  chevron: ['M9 6l6 6-6 6'],
};

export function icon(name: IconName, cls = 'icon'): SVGSVGElement {
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('class', cls);
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.8');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  for (const d of PATHS[name]) {
    const p = document.createElementNS(NS, 'path');
    p.setAttribute('d', d);
    svg.append(p);
  }
  return svg;
}
