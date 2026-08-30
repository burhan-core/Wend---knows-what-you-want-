/**
 * The background field.
 *
 * ADR-0005: three to five blurred radial-gradient blobs, `filter: blur(80px)`,
 * drifting over 20-40s. No shader in v1 - a WebGL mesh would cost a GL context,
 * a bundle and a fallback path for a difference invisible under an 80px blur.
 *
 * The blobs read their colours from `--mood-color-1/2/3`, which the dashboard
 * sets from the mood palette. That indirection is what lets the whole field
 * transition in one place when the mood changes (ADR-0007).
 */

export default function MeshGradient() {
  return (
    <div className="mesh" aria-hidden="true">
      <span className="mesh__blob mesh__blob--1" />
      <span className="mesh__blob mesh__blob--2" />
      <span className="mesh__blob mesh__blob--3" />
      <span className="mesh__blob mesh__blob--4" />
    </div>
  );
}
