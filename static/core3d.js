/* ConsAlex 3D J.A.R.V.I.S. Golden Neural Core Renderer (Zero-CDN HTML5 Canvas 3D) */
(function () {
  const TYPE_COLORS = {
    auto_treino: "#ffb72b",
    texto: "#fff0b3",
    markdown: "#ffe082",
    pasta: "#ff8c1a",
    imagem: "#5ce1e6",
    corpus: "#d49635",
  };

  class JarvisCore3D {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.interactive = Boolean(opts.interactive);
      this.tooltipEl = opts.tooltipEl || null;
      this.onNodeClick = opts.onNodeClick || null;
      this.onBackgroundClick = opts.onBackgroundClick || null;

      this.nodes = [];
      this.edges = [];
      this.nodeMap = new Map();
      this.particles = [];
      this.pulses = [];
      this.shockwaves = [];

      this.rotY = 0.4;
      this.rotX = 0.25;
      this.velY = 0.0045;
      this.velX = 0.0;
      this.zoom = 1.0;
      this.growthScale = 0.85;
      this.targetGrowthScale = 0.85;
      this.totalNodesCount = 0;

      this.selectedId = null;
      this.hoveredId = null;
      this.dragging = false;
      this.dragMoved = false;
      this.lastMouse = { x: 0, y: 0 };
      this.mousePos = { x: -999, y: -999 };
      this.projected = [];

      this.time = 0;
      this.active = true;
      this._initParticles(110);
      this._bindEvents();
      this.resize();
      window.addEventListener("resize", () => this.resize());
      this._loop();
    }

    _initParticles(count) {
      this.particles = [];
      for (let i = 0; i < count; i++) {
        const u = Math.random();
        const v = Math.random();
        const theta = 2 * Math.PI * u;
        const phi = Math.acos(2 * v - 1);
        const r = 0.32 + Math.random() * 0.78;
        this.particles.push({
          theta,
          phi,
          r,
          speed: (0.002 + Math.random() * 0.006) * (Math.random() < 0.5 ? 1 : -1),
          size: 0.7 + Math.random() * 1.9,
          alpha: 0.25 + Math.random() * 0.65,
        });
      }
    }

    resize() {
      const rect = this.canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.w = rect.width;
      this.h = rect.height;
      this.canvas.width = Math.floor(rect.width * dpr);
      this.canvas.height = Math.floor(rect.height * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    setData(graphData) {
      const rawNodes = (graphData && graphData.nodes) || [];
      const rawEdges = (graphData && graphData.edges) || [];
      const stats = (graphData && graphData.stats) || {};
      this.totalNodesCount = stats.total_nodes || rawNodes.length;

      // Dynamic sphere growth based on knowledge volume
      const g = Math.min(1.22, 0.72 + 0.09 * Math.log1p(this.totalNodesCount));
      this.targetGrowthScale = g;

      // Scale particle cloud gently with knowledge count
      const desiredParticles = Math.min(260, Math.max(95, 90 + Math.floor(this.totalNodesCount * 0.45)));
      if (Math.abs(this.particles.length - desiredParticles) > 25) {
        this._initParticles(desiredParticles);
      }

      // Position nodes on 3D Fibonacci spherical shells
      const n = rawNodes.length;
      const goldenAngle = Math.PI * (3 - Math.sqrt(5));
      this.nodes = [];
      this.nodeMap.clear();

      for (let i = 0; i < n; i++) {
        const nd = rawNodes[i];
        const y = n > 1 ? 1 - (i / (n - 1)) * 2 : 0;
        const radiusAtY = Math.sqrt(Math.max(0, 1 - y * y));
        const theta = goldenAngle * i + (nd.id % 7) * 0.13;
        // Shell radius varies slightly by source type for layered J.A.R.V.I.S. depth
        let shellR = 0.88;
        if (nd.source_type === "auto_treino") shellR = 0.96;
        else if (nd.source_type === "imagem") shellR = 1.02;
        else if (nd.source_type === "texto" || nd.source_type === "markdown") shellR = 0.78;
        else if (nd.source_type === "pasta") shellR = 0.84;
        else shellR = 0.68 + ((nd.id % 5) * 0.06);

        const item = {
          ...nd,
          x: Math.cos(theta) * radiusAtY * shellR,
          y: y * shellR,
          z: Math.sin(theta) * radiusAtY * shellR,
          color: TYPE_COLORS[nd.source_type] || "#ffb72b",
          size: Math.min(5.2, 2.1 + Math.log1p(nd.chunks || 1) * 0.85),
        };
        this.nodes.push(item);
        this.nodeMap.set(item.id, item);
      }

      this.edges = rawEdges.filter((e) => this.nodeMap.has(e.src) && this.nodeMap.has(e.dst));
    }

    setSelected(nodeId) {
      this.selectedId = nodeId;
    }

    triggerPulse(nodeId) {
      // Spawn golden shockwave + energy packets along connected filaments
      this.shockwaves.push({ r: 0.05, alpha: 0.95 });
      const node = this.nodeMap.get(nodeId);
      if (node) {
        this.pulses.push({ from: node, to: { x: 0, y: 0, z: 0 }, t: 0, speed: 0.032 });
        for (const e of this.edges) {
          if (e.src === nodeId || e.dst === nodeId) {
            const other = this.nodeMap.get(e.src === nodeId ? e.dst : e.src);
            if (other) {
              this.pulses.push({ from: node, to: other, t: 0, speed: 0.028 + Math.random() * 0.015 });
            }
          }
        }
      } else {
        // Generic core surge
        for (let i = 0; i < Math.min(8, this.nodes.length); i++) {
          const nd = this.nodes[i];
          this.pulses.push({ from: nd, to: { x: 0, y: 0, z: 0 }, t: 0, speed: 0.03 });
        }
      }
      this.velY += 0.016;
    }

    _bindEvents() {
      const c = this.canvas;
      c.addEventListener("mousedown", (ev) => {
        this.dragging = true;
        this.dragMoved = false;
        this.lastMouse = { x: ev.clientX, y: ev.clientY };
      });
      window.addEventListener("mouseup", () => {
        this.dragging = false;
      });
      c.addEventListener("mousemove", (ev) => {
        const rect = c.getBoundingClientRect();
        this.mousePos = { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
        if (this.dragging && this.interactive) {
          const dx = ev.clientX - this.lastMouse.x;
          const dy = ev.clientY - this.lastMouse.y;
          if (Math.abs(dx) + Math.abs(dy) > 3) this.dragMoved = true;
          this.rotY += dx * 0.008;
          this.rotX = Math.max(-1.35, Math.min(1.35, this.rotX + dy * 0.008));
          this.velY = dx * 0.0012;
          this.lastMouse = { x: ev.clientX, y: ev.clientY };
        }
      });
      c.addEventListener("mouseleave", () => {
        this.mousePos = { x: -999, y: -999 };
        this.hoveredId = null;
        if (this.tooltipEl) this.tooltipEl.style.display = "none";
      });
      if (this.interactive) {
        c.addEventListener("wheel", (ev) => {
          ev.preventDefault();
          this.zoom = Math.max(0.55, Math.min(2.3, this.zoom - ev.deltaY * 0.0009));
        }, { passive: false });
      }
      c.addEventListener("click", () => {
        if (this.dragMoved) return;
        if (this.hoveredId != null && this.onNodeClick) {
          this.selectedId = this.hoveredId;
          this.onNodeClick(this.hoveredId);
        } else if (this.onBackgroundClick) {
          this.onBackgroundClick();
        }
      });
    }

    _project(x, y, z, baseR, cx, cy, cosY, sinY, cosX, sinX) {
      const x1 = x * cosY - z * sinY;
      const z1 = x * sinY + z * cosY;
      const y2 = y * cosX - z1 * sinX;
      const z2 = y * sinX + z1 * cosX;
      const fov = 3.2;
      const scale = fov / (fov - z2);
      return {
        sx: cx + x1 * baseR * scale,
        sy: cy + y2 * baseR * scale,
        z: z2,
        scale,
      };
    }

    _drawRing(ctx, baseR, cx, cy, cosY, sinY, cosX, sinX, tiltX, tiltZ, radiusMult, color, lineWidth) {
      const segs = 72;
      ctx.beginPath();
      const ctX = Math.cos(tiltX), stX = Math.sin(tiltX);
      const ctZ = Math.cos(tiltZ), stZ = Math.sin(tiltZ);
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        let rx = Math.cos(a) * radiusMult;
        let ry = Math.sin(a) * radiusMult;
        let rz = 0;
        // Tilt X
        const y1 = ry * ctX - rz * stX;
        const z1 = ry * stX + rz * ctX;
        // Tilt Z
        const x2 = rx * ctZ - y1 * stZ;
        const y2 = rx * stZ + y1 * ctZ;
        const p = this._project(x2, y2, z1, baseR, cx, cy, cosY, sinY, cosX, sinX);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }

    _loop() {
      if (!this.active) return;
      requestAnimationFrame(() => this._loop());
      if (!this.w || !this.h) return;

      this.time += 0.016;
      this.growthScale += (this.targetGrowthScale - this.growthScale) * 0.04;
      if (!this.dragging) {
        this.rotY += this.velY;
        this.velY += (0.0042 - this.velY) * 0.03;
      }

      const ctx = this.ctx;
      const w = this.w, h = this.h;
      const cx = w * 0.5, cy = h * 0.5;
      const baseR = Math.min(w, h) * 0.34 * this.growthScale * this.zoom;

      ctx.clearRect(0, 0, w, h);

      const cosY = Math.cos(this.rotY), sinY = Math.sin(this.rotY);
      const cosX = Math.cos(this.rotX), sinX = Math.sin(this.rotX);

      // 1. Ambient golden holographic halo behind sphere
      const halo = ctx.createRadialGradient(cx, cy, baseR * 0.05, cx, cy, baseR * 1.48);
      halo.addColorStop(0, "rgba(255, 224, 130, 0.38)");
      halo.addColorStop(0.28, "rgba(255, 168, 20, 0.20)");
      halo.addColorStop(0.68, "rgba(200, 100, 0, 0.06)");
      halo.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = halo;
      ctx.fillRect(0, 0, w, h);

      ctx.save();
      ctx.globalCompositeOperation = "lighter";

      // 2. Concentric J.A.R.V.I.S. orbital energy rings
      this._drawRing(ctx, baseR, cx, cy, cosY, sinY, cosX, sinX, 1.15 + Math.sin(this.time * 0.5) * 0.15, this.time * 0.25, 1.06, "rgba(255, 185, 45, 0.34)", 1.3);
      this._drawRing(ctx, baseR, cx, cy, cosY, sinY, cosX, sinX, 0.45, -this.time * 0.32, 0.94, "rgba(255, 145, 15, 0.28)", 1.1);
      this._drawRing(ctx, baseR, cx, cy, cosY, sinY, cosX, sinX, 1.95, this.time * 0.18, 0.62, "rgba(255, 225, 135, 0.32)", 1.0);
      this._drawRing(ctx, baseR, cx, cy, cosY, sinY, cosX, sinX, 0.85, this.time * 0.4, 0.34, "rgba(255, 240, 190, 0.48)", 1.4);

      // 3. Swirling golden volumetric particles
      for (const pt of this.particles) {
        pt.theta += pt.speed;
        const px = Math.sin(pt.phi) * Math.cos(pt.theta) * pt.r;
        const py = Math.cos(pt.phi) * pt.r;
        const pz = Math.sin(pt.phi) * Math.sin(pt.theta) * pt.r;
        const pr = this._project(px, py, pz, baseR, cx, cy, cosY, sinY, cosX, sinX);
        const depthA = Math.max(0.12, Math.min(1, (pr.z + 1.3) / 2.3)) * pt.alpha;
        ctx.fillStyle = "rgba(255, 196, 66, " + (depthA * 0.72).toFixed(3) + ")";
        ctx.beginPath();
        ctx.arc(pr.sx, pr.sy, pt.size * pr.scale * 0.7, 0, Math.PI * 2);
        ctx.fill();
      }

      // 4. Project all knowledge nodes
      const projMap = new Map();
      this.projected = [];
      for (const nd of this.nodes) {
        const pr = this._project(nd.x, nd.y, nd.z, baseR, cx, cy, cosY, sinY, cosX, sinX);
        const item = { node: nd, ...pr };
        projMap.set(nd.id, item);
        this.projected.push(item);
      }

      // 5. Radial golden spokes from key nodes to central singularity
      for (let i = 0; i < this.projected.length; i += Math.max(1, Math.floor(this.projected.length / 26))) {
        const p = this.projected[i];
        const a = Math.max(0.06, Math.min(0.26, (p.z + 1.2) * 0.12));
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(p.sx, p.sy);
        ctx.strokeStyle = "rgba(255, 175, 35, " + a.toFixed(3) + ")";
        ctx.lineWidth = 0.75;
        ctx.stroke();
      }

      // 6. Synaptic golden filaments (edges between trained nodes)
      for (const e of this.edges) {
        const a = projMap.get(e.src);
        const b = projMap.get(e.dst);
        if (!a || !b) continue;
        const isFocus = (this.selectedId === e.src || this.selectedId === e.dst || this.hoveredId === e.src || this.hoveredId === e.dst);
        const avgZ = (a.z + b.z) * 0.5;
        const alpha = isFocus ? 0.85 : Math.max(0.07, Math.min(0.42, (avgZ + 1.2) * 0.16 + e.weight * 0.22));
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.strokeStyle = isFocus ? "rgba(255, 244, 188, " + alpha.toFixed(3) + ")" : "rgba(255, 182, 42, " + alpha.toFixed(3) + ")";
        ctx.lineWidth = isFocus ? 1.8 : 0.85;
        ctx.stroke();
      }

      // 7. Live training energy pulses
      for (let i = this.pulses.length - 1; i >= 0; i--) {
        const pl = this.pulses[i];
        pl.t += pl.speed;
        if (pl.t >= 1) {
          this.pulses.splice(i, 1);
          continue;
        }
        const lx = pl.from.x + (pl.to.x - pl.from.x) * pl.t;
        const ly = pl.from.y + (pl.to.y - pl.from.y) * pl.t;
        const lz = pl.from.z + (pl.to.z - pl.from.z) * pl.t;
        const pr = this._project(lx, ly, lz, baseR, cx, cy, cosY, sinY, cosX, sinX);
        ctx.fillStyle = "rgba(255, 250, 215, 0.95)";
        ctx.beginPath();
        ctx.arc(pr.sx, pr.sy, 3.6 * pr.scale, 0, Math.PI * 2);
        ctx.fill();
      }

      // 8. Expanding shockwave rings on new training
      for (let i = this.shockwaves.length - 1; i >= 0; i--) {
        const sw = this.shockwaves[i];
        sw.r += 0.032;
        sw.alpha *= 0.93;
        if (sw.alpha < 0.03) {
          this.shockwaves.splice(i, 1);
          continue;
        }
        ctx.beginPath();
        ctx.arc(cx, cy, baseR * sw.r, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(255, 224, 130, " + sw.alpha.toFixed(3) + ")";
        ctx.lineWidth = 2.2;
        ctx.stroke();
      }

      // 9. Central pulsing J.A.R.V.I.S. singularity core
      const corePulse = 1 + Math.sin(this.time * 3.1) * 0.09;
      const coreR = Math.max(12, baseR * 0.16 * corePulse);
      const cg = ctx.createRadialGradient(cx, cy, 1, cx, cy, coreR * 2.4);
      cg.addColorStop(0, "rgba(255, 252, 232, 0.98)");
      cg.addColorStop(0.28, "rgba(255, 200, 60, 0.85)");
      cg.addColorStop(0.65, "rgba(255, 130, 0, 0.25)");
      cg.addColorStop(1, "rgba(255, 120, 0, 0)");
      ctx.fillStyle = cg;
      ctx.beginPath();
      ctx.arc(cx, cy, coreR * 2.4, 0, Math.PI * 2);
      ctx.fill();

      // 10. Draw sorted knowledge nodes & detect hover
      this.projected.sort((a, b) => a.z - b.z);
      let closestHover = null;
      let closestDist = 18;
      for (const p of this.projected) {
        const nd = p.node;
        const isSel = nd.id === this.selectedId;
        const isHov = nd.id === this.hoveredId;
        const r = nd.size * p.scale * (isSel ? 1.7 : isHov ? 1.45 : 1.0);
        const depthAlpha = Math.max(0.28, Math.min(1, (p.z + 1.35) / 2.2));

        // Glow
        ctx.fillStyle = nd.color;
        ctx.globalAlpha = isSel || isHov ? 0.95 : depthAlpha * 0.85;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
        ctx.fill();

        if (isSel || isHov) {
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, r * 2.2, 0, Math.PI * 2);
          ctx.strokeStyle = "#fff3c4";
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }

        const dx = p.sx - this.mousePos.x;
        const dy = p.sy - this.mousePos.y;
        const d = Math.hypot(dx, dy);
        if (d < closestDist) {
          closestDist = d;
          closestHover = p;
        }
      }
      ctx.globalAlpha = 1;
      ctx.restore();

      // Update tooltip
      this.hoveredId = closestHover ? closestHover.node.id : null;
      if (this.tooltipEl) {
        if (closestHover) {
          const nd = closestHover.node;
          this.tooltipEl.innerHTML =
            "<strong>" + escapeHtml(nd.title) + "</strong><br/><span style='color:#ffb72b'>" +
            escapeHtml(nd.source_type.toUpperCase()) + "</span> • " + nd.chunks + " blocos";
          this.tooltipEl.style.display = "block";
          this.tooltipEl.style.left = Math.min(w - 220, closestHover.sx + 14) + "px";
          this.tooltipEl.style.top = Math.max(8, closestHover.sy - 14) + "px";
        } else {
          this.tooltipEl.style.display = "none";
        }
      }
    }
  }

  function escapeHtml(s) {
    return String(s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  window.JarvisCore3D = JarvisCore3D;
})();
