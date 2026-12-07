  async function makeRouteGif(algorithms, selection, speed, onProgress) {
    const { seed, horizon, episode } = selection;
    const mapWidth = Math.max(560, Math.round(mapExtent.width * .8));
    const mapHeight = Math.round(mapWidth * mapExtent.height / mapExtent.width), mapTop = 262;
    const panelWidth = mapWidth + 40, gap = 16, margin = 24;
    const width = margin * 2 + panelWidth * algorithms.length + gap * (algorithms.length - 1);
    const mapBottom = mapTop + mapHeight, height = mapBottom + 210;
    const actionDuration = stepMs / speed;
    const fontFamily = 'system-ui, -apple-system, "Noto Sans KR", sans-serif';
    const ink = "#172338", muted = "#53647c", green = "#215c35", red = "#b42318";
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) throw new Error("브라우저에서 GIF 생성에 필요한 Canvas 2D 기능을 사용할 수 없습니다.");
    const actors = algorithms.map((algorithm, index) => ({
      algorithm, index: `gif-${index}`, x: margin + index * (panelWidth + gap),
      trace: data.routes[`${algorithm.id}/${seed}/${horizon}`][episode],
      map: svgElement("svg", { xmlns: svgNS }),
      image: new Image(), frameIndex: -1,
    }));
    const lastStep = Math.max(...actors.map(actor => actor.trace.length));
    const totalFrames = lastStep + 1; // Initial state, then one frame per completed action.
    const serializer = new XMLSerializer();
    async function loadBoard(actor, count) {
      if (actor.frameIndex === count) return; // An early finisher stays on its last cell.
      drawMap(actor, actor.trace, count, stateAt(actor.trace, count), horizon);
      const map = actor.map;
      map.setAttribute("viewBox", `0 0 ${mapExtent.width} ${mapExtent.height}`);
      map.setAttribute("width", mapWidth);
      map.setAttribute("height", mapHeight);
      map.setAttribute("font-family", fontFamily);
      const url = URL.createObjectURL(new Blob([serializer.serializeToString(map)], { type: "image/svg+xml;charset=utf-8" }));
      try {
        actor.image.src = url;
        await actor.image.decode();
        actor.frameIndex = count;
      } finally {
        URL.revokeObjectURL(url);
      }
    }

    // Fixed global colors include both terminal outcomes before the first frame is encoded.
    // White-to-ink ramps preserve antialiased text/paths without frame-to-frame palette flicker.
    const baseColors = [ink, muted, "#c6ceda", "#e4f4e9", "#edf3fc", "#713600", green, red, "#f3f6fa",
      ...data.algorithms.map(algorithm => routeStyles[algorithm.id].color)];
    const palette = [[255, 255, 255]];
    const colorContext = document.createElement("canvas").getContext("2d");
    const shades = Math.floor(255 / baseColors.length);
    for (const color of baseColors) {
      colorContext.clearRect(0, 0, 1, 1);
      colorContext.fillStyle = color;
      colorContext.fillRect(0, 0, 1, 1);
      const rgb = colorContext.getImageData(0, 0, 1, 1).data;
      for (let shade = 1; shade <= shades; shade++) {
        palette.push([0, 1, 2].map(channel => Math.round(255 + (rgb[channel] - 255) * shade / shades)));
      }
    }
    function text(value, x, y, size = 22, color = ink, weight = 400) {
      context.font = `${weight} ${size}px ${fontFamily}`;
      context.fillStyle = color;
      context.fillText(value, x, y);
    }
    function wrappedText(value, x, y, maxWidth) {
      context.font = `600 22px ${fontFamily}`;
      let line = "", lineIndex = 0;
      for (const character of value) {
        if (line && context.measureText(line + character).width > maxWidth) {
          text(line, x, y + lineIndex * 29, 22, ink, 600);
          line = "";
          lineIndex++;
        }
        line += character;
      }
      if (line) text(line, x, y + lineIndex * 29, 22, ink, 600);
    }
    async function renderFrame(completed) {
      await Promise.all(actors.map(actor => loadBoard(actor, Math.min(completed, actor.trace.length))));
      context.fillStyle = "white";
      context.fillRect(0, 0, width, height);
      text(`창고 배송 · ${data.rewardLabel} · 선택 사례 경로`, margin, 44, 30, ink, 750);
      text(`학습 시드 ${seed} · 마감 ${horizon} step · 최종 시험 ${episode}번`, margin, 79, 24);
      text(`시나리오 시드 ${data.scenarioSeeds[horizon][episode]} · 1 step씩 재생 · ${speed}배속`, margin, 108, 22, muted);
      text(`${completed} / ${horizon} step${completed === 0 ? " · 출발 준비" : completed === lastStep ? " · 최종 상태" : ""}`, margin, 138, 24, ink, 750);
      for (const actor of actors) {
        const { trace, algorithm, x } = actor;
        const count = Math.min(completed, trace.length);
        const state = stateAt(trace, count);
        const success = state.mask === allDelivered;
        const timeout = count >= horizon && !success;
        const status = success ? "3건 완료" : timeout ? "마감 · 미완료" : completed === 0 ? "적재소 D · 출발 준비" : "배송 진행 중";
        context.strokeStyle = "#c6ceda";
        context.lineWidth = 1;
        context.strokeRect(x + 0.5, 152.5, panelWidth - 1, height - 200);
        context.fillStyle = routeStyles[algorithm.id].color;
        context.fillRect(x, 152, panelWidth, 5);
        text(algorithm.name, x + 20, 187, 30, ink, 750);
        text(status, x + 20, 217, 25, success ? green : timeout ? red : ink, 700);
        text(`실제 배송 순서: ${deliveryOrder(trace, count)}`, x + 20, 248, 25, ink, 700);
        context.drawImage(actor.image, x + 20, mapTop);
        const action = count ? `${count} step · ${eventText(trace, count - 1, horizon).text}` : "적재소 D에서 출발 준비";
        wrappedText(action, x + 20, mapBottom + 28, panelWidth - 40);
        text(`경과 ${count}/${horizon} step · 배송 ${deliveredCount(state.mask)}/${data.grid.stations.length}건 · 적재 ${cargoNames[state.load]}`, x + 20, mapBottom + 106, 22, ink, 650);
        const busyIndex = Math.max(0, count - 1);
        text(success ? `${count} step에 3건 완료·종료` : timeout ? "마감까지 세 주문을 모두 배송하지 못했습니다."
          : `혼잡: ${trace[busyIndex][1] === 0 ? "A" : "B"} 게이트 (${busyIndex + 1}번째 행동 직전)`, x + 20, mapBottom + 138, 22, ink);
      }
      text("선택한 시험 1회의 경로 · 전체 시험의 성공률이 아님", margin, height - 18, 24, ink, 650);
    }
    const encoder = gifCodec.GIFEncoder();
    if (onProgress) onProgress(0, totalFrames);
    for (let completed = 0; completed <= lastStep; completed++) {
      await renderFrame(completed);
      const rgba = context.getImageData(0, 0, width, height).data;
      const indexed = gifCodec.applyPalette(rgba, palette, "rgb565");
      encoder.writeFrame(indexed, width, height, {
        ...(completed === 0 ? { palette, repeat: 0 } : {}),
        delay: actionDuration * (completed === 0 ? 2 : completed === lastStep ? 5 : 1), dispose: 1,
      });
      if (onProgress) onProgress(completed + 1, totalFrames);
      // Yield between frames so progress is painted without touching the live replay clock.
      await new Promise(resolve => setTimeout(resolve, 0));
    }
    encoder.finish();
    return new Blob([encoder.bytesView()], { type: "image/gif" });
  }
