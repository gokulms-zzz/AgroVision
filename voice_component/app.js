/* AgroVision voice assistant component.
 *
 * Two modes share this file:
 *   guide  - asks for each of the seven values, listens, validates and sends
 *            the completed set back to Streamlit.
 *   speak  - reads a recommendation aloud, with a replay/stop button.
 *
 * All visible text is supplied by app.py in the selected language.  Speech is
 * provided by the browser, so no audio leaves the page through this component.
 */
(function () {
  "use strict";

  var GUIDE_STATE_KEY = "agrovision_voice_guide_v1";
  var LAST_AUTO_KEY = "agrovision_voice_last_auto_speech";
  var FEATURE_COUNT = 7;

  // Pacing of the guided conversation.
  var GAP_MS = 12000;          // pause after a value is read back (10-15 s)
  var LISTEN_DELAY_MS = 700;   // let the speaker tail die before the mic opens
  var RESUME_DELAY_MS = 700;   // settle the re-rendered panel before speaking again
  var RETRY_DELAY_MS = 1500;   // pause before re-asking after a misheard answer
  var MAX_RETRIES = 2;         // automatic re-asks per question before waiting for a tap
  var STUCK_MS = 45000;        // a single chunk never legitimately takes this long

  var $ = function (id) { return document.getElementById(id); };
  var args = null;
  var mode = null;
  var initialized = false;

  var values = {};
  var currentStep = 0;
  var completed = false;
  var transcripts = [];
  var lastSentTs = 0;
  var autoRead = true;
  var heardText = "";
  var transientMessage = "";
  var recognition = null;
  var listening = false;
  var processedFinal = false;
  var lastRecognitionError = false;
  var intentionalStop = false;

  var activeSpeechToken = 0;
  var currentUtterance = null;  // strong reference: Chrome drops onend on GC'd utterances
  var flowToken = 0;            // bumped whenever the guided sequence is cancelled/replaced
  var phase = "idle";           // idle | readback | gap
  var gapTick = null;
  var gapRemaining = 0;
  var retryCount = 0;
  var guideSpeaking = false;
  var speakerSpeaking = false;
  var speakerEverPlayed = false;
  var speakerSpeechId = "";
  var heightQueued = false;

  var SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition || null;

  function copy() { return (args && args.copy) || {}; }

  function format(template, extra) {
    var all = Object.assign({}, copy(), extra || {});
    return String(template == null ? "" : template).replace(/\{(\w+)\}/g, function (match, key) {
      return all[key] == null ? match : String(all[key]);
    });
  }

  function setText(id, text) {
    var element = $(id);
    if (element) element.textContent = text == null ? "" : String(text);
  }

  function synthAvailable() {
    return typeof window.speechSynthesis !== "undefined" &&
      typeof window.SpeechSynthesisUtterance !== "undefined";
  }

  function send(type, payload) {
    var message = Object.assign({ isStreamlitMessage: true, type: type }, payload || {});
    try { window.parent.postMessage(message, "*"); } catch (error) { /* iframe not ready */ }
  }

  var Streamlit = {
    ready: function () { send("streamlit:componentReady", { apiVersion: 1 }); },
    value: function (value) { send("streamlit:setComponentValue", { value: value, dataType: "json" }); },
    height: function (height) { send("streamlit:setFrameHeight", { height: height }); }
  };

  function scheduleHeight() {
    if (heightQueued) return;
    heightQueued = true;
    window.requestAnimationFrame(function () {
      heightQueued = false;
      var height = Math.max(
        document.body ? document.body.scrollHeight : 0,
        document.documentElement ? document.documentElement.scrollHeight : 0,
        80
      );
      Streamlit.height(height);
    });
  }

  function showOnly(viewId) {
    ["guideView", "doneView", "blockedView", "speakerView"].forEach(function (id) {
      var node = $(id);
      if (node) node.hidden = id !== viewId;
    });
    var boot = $("bootStatus");
    if (boot) boot.hidden = true;
    scheduleHeight();
  }

  function applyCompact() {
    if (!document.body) return;
    document.body.classList.toggle("voice-compact", Boolean(args && args.compact));
  }

  function formatNumber(value) {
    if (value == null || !isFinite(Number(value))) return "";
    return String(Number(Number(value).toFixed(2)));
  }

  function featureType(feature) {
    return feature && feature.type === "choice" ? "choice" : "number";
  }

  function optionList(feature) {
    return (feature && Array.isArray(feature.options)) ? feature.options : [];
  }

  function findOption(feature, value) {
    var options = optionList(feature);
    var target = String(value == null ? "" : value);
    for (var i = 0; i < options.length; i += 1) {
      if (String(options[i].value) === target) return options[i];
    }
    return null;
  }

  function formatValue(feature, value) {
    if (featureType(feature) === "choice") {
      var option = findOption(feature, value);
      return option && option.label != null ? String(option.label) : String(value == null ? "" : value);
    }
    return formatNumber(value);
  }

  function isFilled(feature) {
    if (!Object.prototype.hasOwnProperty.call(values, feature.key)) return false;
    if (featureType(feature) === "choice") {
      return String(values[feature.key] == null ? "" : values[feature.key]).trim() !== "";
    }
    return isFinite(Number(values[feature.key]));
  }

  function currentFeature() {
    if (!args || !args.features) return null;
    return args.features[currentStep] || null;
  }

  function findNextMissing(start) {
    var features = (args && args.features) || [];
    var i;
    for (i = start; i < features.length; i += 1) {
      if (!isFilled(features[i])) return i;
    }
    for (i = 0; i < start && i < features.length; i += 1) {
      if (!isFilled(features[i])) return i;
    }
    return -1;
  }

  // ---------------------------------------------------------------- storage

  function saveGuideState() {
    try {
      window.sessionStorage.setItem(GUIDE_STATE_KEY, JSON.stringify({
        values: values,
        currentStep: currentStep,
        completed: completed,
        autoRead: autoRead,
        lastTs: lastSentTs,
        transcripts: transcripts.slice(-20)
      }));
    } catch (error) { /* private mode or blocked storage */ }
  }

  function loadGuideState() {
    try {
      var saved = JSON.parse(window.sessionStorage.getItem(GUIDE_STATE_KEY) || "null");
      if (!saved || typeof saved !== "object") return false;
      if (saved.values && typeof saved.values === "object") values = saved.values;
      if (typeof saved.currentStep === "number") currentStep = saved.currentStep;
      if (Array.isArray(saved.transcripts)) transcripts = saved.transcripts;
      if (typeof saved.lastTs === "number") lastSentTs = saved.lastTs;
      completed = Boolean(saved.completed);
      autoRead = saved.autoRead !== false;
      return true;
    } catch (error) {
      // ignore corrupt state
    }
    return false;
  }

  function clearGuideState() {
    try { window.sessionStorage.removeItem(GUIDE_STATE_KEY); } catch (error) { /* ignore */ }
  }

  // ------------------------------------------------------------------ speech

  function pickVoice(locale) {
    if (!synthAvailable() || !window.speechSynthesis.getVoices) return null;
    var voices = window.speechSynthesis.getVoices();
    if (!voices || !voices.length) return null;
    var target = String(locale || "").toLowerCase().replace(/_/g, "-");
    var short = target.split("-")[0];
    var exact = voices.filter(function (voice) {
      return String(voice.lang || "").toLowerCase().replace(/_/g, "-") === target;
    });
    if (exact.length) return exact[0];
    var family = voices.filter(function (voice) {
      return String(voice.lang || "").toLowerCase().indexOf(short) === 0;
    });
    return family.length ? family[0] : null;
  }

  function chunkText(text) {
    var clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean) return [];
    // Split only where punctuation is followed by a space, so "6.5" stays whole.
    var pieces = clean.split(/(?<=[.!?।])\s+/);
    var chunks = [];
    var buffer = "";
    pieces.forEach(function (piece) {
      var candidate = (buffer ? buffer + " " : "") + piece.trim();
      if (candidate.length > 120 && buffer) {
        chunks.push(buffer.trim());
        buffer = piece.trim();
      } else {
        buffer = candidate;
      }
    });
    if (buffer.trim()) chunks.push(buffer.trim());
    return chunks;
  }

  function cancelSpeech() {
    activeSpeechToken += 1;
    if (synthAvailable()) {
      try { window.speechSynthesis.cancel(); } catch (error) { /* ignore */ }
    }
    guideSpeaking = false;
    speakerSpeaking = false;
  }

  // Speaks `text` in short chunks and calls options.onDone only after the LAST
  // chunk has genuinely finished.  Advancing never depends on a fixed timer
  // that can expire while the voice is still talking (the old behaviour, which
  // let the next step cancel a question half way through).
  function speakText(text, options) {
    options = options || {};
    if (!synthAvailable() || !String(text || "").trim()) {
      if (options.onDone) options.onDone(false);
      return;
    }
    cancelSpeech();
    var token = activeSpeechToken;
    var chunks = chunkText(text);
    var index = 0;
    try { window.speechSynthesis.resume(); } catch (error) { /* ignore */ }

    function finish() {
      if (token !== activeSpeechToken) return;
      currentUtterance = null;
      if (options.onState) options.onState(false);
      if (options.onDone) options.onDone(true);
    }

    function nextChunk() {
      if (token !== activeSpeechToken) return;
      if (index >= chunks.length) { finish(); return; }
      var chunk = chunks[index];
      index += 1;
      var utterance = new window.SpeechSynthesisUtterance(chunk);
      utterance.lang = (args && args.locale) || "en-IN";
      var voice = pickVoice(utterance.lang);
      if (voice) utterance.voice = voice;
      utterance.rate = options.rate || 0.94;
      utterance.pitch = 1.0;
      currentUtterance = utterance;

      var settled = false;
      var startedAt = Date.now();
      // Safety net for engines that never fire onend.  It only advances once
      // the engine reports it is idle, never merely because time has passed.
      var watchdog = window.setInterval(function () {
        if (settled) return;
        if (token !== activeSpeechToken) { settle(); return; }
        var engine = window.speechSynthesis;
        var age = Date.now() - startedAt;
        if (engine.speaking || engine.pending) {
          if (age > STUCK_MS) {
            try { engine.cancel(); } catch (error) { /* ignore */ }
            settle();
          }
          return;
        }
        if (age > 1500) settle();
      }, 300);

      function settle() {
        if (settled) return;
        settled = true;
        window.clearInterval(watchdog);
        if (token !== activeSpeechToken) return;
        nextChunk();
      }

      utterance.onend = settle;
      utterance.onerror = function (event) {
        if (event && (event.error === "interrupted" || event.error === "canceled")) return;
        settle();
      };
      if (options.onState) options.onState(true);
      try {
        window.speechSynthesis.speak(utterance);
      } catch (error) {
        settle();
      }
    }

    // Chrome can drop an utterance queued in the same tick as cancel().
    window.setTimeout(nextChunk, 80);
  }

  // ------------------------------------------------------------- recognition

  function createRecognition() {
    if (!SpeechRecognitionCtor) return null;
    var instance = new SpeechRecognitionCtor();
    instance.interimResults = true;
    instance.continuous = false;
    instance.maxAlternatives = 1;

    instance.onstart = function () {
      listening = true;
      transientMessage = "";
      lastRecognitionError = false;
      processedFinal = false;
      updateGuideUI();
      scheduleHeight();
    };

    instance.onresult = function (event) {
      var interim = "";
      var finalText = "";
      var i;
      for (i = event.resultIndex; i < event.results.length; i += 1) {
        var result = event.results[i];
        var spoken = result[0] ? result[0].transcript : "";
        if (result.isFinal) finalText += " " + spoken;
        else interim += " " + spoken;
      }
      interim = interim.trim();
      finalText = finalText.trim();
      if (interim) {
        heardText = interim;
        updateGuideUI();
      }
      if (finalText && !processedFinal) {
        processedFinal = true;
        heardText = finalText;
        updateGuideUI();
        handleTranscript(finalText);
      }
    };

    instance.onerror = function (event) {
      listening = false;
      var code = event && event.error ? event.error : "unknown";
      if (code === "aborted" || intentionalStop) {
        updateGuideUI();
        return;
      }
      lastRecognitionError = true;
      var c = copy();
      var message = c.unknownError;
      if (code === "not-allowed" || code === "service-not-allowed") message = c.permissionError;
      else if (code === "network") message = c.networkError;
      else if (code === "no-speech") message = c.noSpeech;
      else if (code === "audio-capture") message = c.audioCapture;
      else if (code === "language-not-supported") message = c.languageError;
      showTransientMessage(message, true, code === "no-speech");
    };

    instance.onend = function () {
      var wasListening = listening;
      listening = false;
      if (!processedFinal && !lastRecognitionError && !intentionalStop && wasListening) {
        showTransientMessage(copy().noSpeech, true, true);
      } else {
        if (intentionalStop) transientMessage = "";
        updateGuideUI();
      }
      intentionalStop = false;
      scheduleHeight();
    };

    return instance;
  }

  function beginListening() {
    if (!args || mode !== "guide" || !currentFeature()) return;
    if (!SpeechRecognitionCtor) {
      showBlocked(copy().unsupported);
      return;
    }
    if (!recognition) recognition = createRecognition();
    if (!recognition) {
      showBlocked(copy().unsupported);
      return;
    }
    cancelSpeech();
    transientMessage = "";
    heardText = "";
    processedFinal = false;
    lastRecognitionError = false;
    intentionalStop = false;
    try {
      recognition.lang = args.locale || "en-IN";
      recognition.start();
      listening = true;
      updateGuideUI();
    } catch (error) {
      if (error && error.name === "InvalidStateError") {
        listening = true;
        updateGuideUI();
      } else {
        listening = false;
        showTransientMessage(copy().unknownError, true);
      }
    }
  }

  function stopListening() {
    intentionalStop = true;
    listening = false;
    if (recognition) {
      try { recognition.stop(); } catch (error) { /* ignore */ }
    }
    transientMessage = "";
    updateGuideUI();
  }

  // ---------------------------------------------------------------- guidance

  function updateProgress() {
    var bar = $("progressStrips");
    if (!bar || !args || !args.features) return;
    bar.style.gridTemplateColumns = "repeat(" + args.features.length + ", 1fr)";
    bar.innerHTML = "";
    args.features.forEach(function (feature, index) {
      var strip = document.createElement("span");
      if (isFilled(feature)) strip.className = "is-filled";
      else if (index === currentStep && !completed) strip.className = "is-current";
      bar.appendChild(strip);
    });
  }

  function updateGuideUI() {
    if (!args || mode !== "guide") return;
    if (completed) { showDoneUI(); return; }
    showOnly("guideView");
    var c = copy();
    var feature = currentFeature();

    setText("stepLabel", format(c.step, { step: currentStep + 1, total: args.features.length }));
    setText("languageChip", args.languageName || "");
    setText("promptText", feature ? feature.prompt : "");

    var mic = $("micButton");
    var status = c.ready;
    if (listening) status = c.listening;
    else if (guideSpeaking) status = c.reading;
    else if (phase === "gap") status = gapLabel();
    else if (transientMessage) status = transientMessage;
    setText("statusText", status);
    setText("heardText", heardText ? format(c.heard, { text: heardText }) : "");

    if (mic) {
      mic.classList.toggle("is-listening", Boolean(listening));
      mic.classList.toggle("is-speaking", Boolean(guideSpeaking && !listening));
      mic.setAttribute("aria-label", listening ? c.listening : c.start);
      mic.setAttribute("aria-pressed", listening ? "true" : "false");
      mic.disabled = !SpeechRecognitionCtor;
    }

    var back = $("backButton");
    if (back) {
      back.textContent = c.back || "";
      back.disabled = currentStep <= 0;
    }
    setText("restartButton", c.restart || "");
    setText("readToggleLabel", c.readAloud || "");
    setText("tipText", c.tip || "");
    var toggle = $("readToggle");
    if (toggle) toggle.checked = autoRead;

    updateProgress();
    scheduleHeight();
  }

  function gapLabel() {
    var c = copy();
    if (c.nextIn) return format(c.nextIn, { seconds: gapRemaining });
    return "\u23f1 " + gapRemaining + "s";
  }

  function clearGap() {
    if (gapTick) window.clearInterval(gapTick);
    gapTick = null;
    gapRemaining = 0;
  }

  // Cancels any pending step of the guided sequence (gap, retry, listen delay).
  function cancelFlow() {
    flowToken += 1;
    clearGap();
    phase = "idle";
  }

  function haltAll() {
    cancelFlow();
    cancelSpeech();
    stopListening();
    retryCount = 0;
  }

  function showTransientMessage(message, speakIt, retry) {
    transientMessage = message;
    updateGuideUI();
    var token = flowToken;
    if (speakIt && autoRead && synthAvailable()) {
      speakText(message, {
        onState: function (on) { guideSpeaking = on; updateGuideUI(); },
        onDone: function () {
          guideSpeaking = false;
          updateGuideUI();
          if (retry && token === flowToken && !completed) scheduleRetry();
        }
      });
    }
  }

  // After a misheard answer, read the question again and listen again, but
  // give up after MAX_RETRIES so a silent room does not loop forever.
  function scheduleRetry() {
    if (retryCount >= MAX_RETRIES) return;
    retryCount += 1;
    var token = flowToken;
    window.setTimeout(function () {
      if (token !== flowToken || completed || listening || guideSpeaking) return;
      askCurrentQuestion();
    }, RETRY_DELAY_MS);
  }

  // Read the whole question aloud, THEN open the microphone.
  function askCurrentQuestion() {
    var feature = currentFeature();
    if (!feature) return;
    cancelFlow();
    var token = flowToken;
    transientMessage = "";
    heardText = "";
    if (!(autoRead && synthAvailable())) {
      beginListening();
      return;
    }
    updateGuideUI();
    speakText(feature.prompt, {
      rate: 0.92,
      onState: function (on) { guideSpeaking = on; updateGuideUI(); },
      onDone: function () {
        guideSpeaking = false;
        if (token !== flowToken || !args || mode !== "guide" || completed) return;
        updateGuideUI();
        window.setTimeout(function () {
          if (token === flowToken && !completed) beginListening();
        }, LISTEN_DELAY_MS);
      }
    });
  }

  function moveToNextQuestion() {
    cancelFlow();
    var next = findNextMissing(currentStep + 1);
    if (next === -1) { finishGuide(); return; }
    currentStep = next;
    heardText = "";
    transientMessage = "";
    saveGuideState();
    if (autoRead && synthAvailable()) askCurrentQuestion();
    else updateGuideUI();
  }

  // Waits GAP_MS (with a visible countdown), then asks the next question.
  function startGap(token) {
    clearGap();
    phase = "gap";
    gapRemaining = Math.max(1, Math.round(GAP_MS / 1000));
    updateGuideUI();
    gapTick = window.setInterval(function () {
      if (token !== flowToken) { clearGap(); return; }
      gapRemaining -= 1;
      if (gapRemaining <= 0) moveToNextQuestion();
      else updateGuideUI();
    }, 1000);
  }

  function finishGuide() {
    cancelFlow();
    completed = true;
    lastSentTs = Date.now();
    saveGuideState();
    showDoneUI();
    sendResult();
  }

  function comparableSpeech(text) {
    return String(text == null ? "" : text)
      .toLowerCase()
      .replace(/[^\p{L}\p{N}]+/gu, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  // On some devices (and with Bluetooth speakers) the microphone can pick up
  // the tail of the just-spoken question.  Its range numbers are valid
  // readings, so without this guard "between 20.21 and 298.56" would be saved
  // as the farmer's answer.  A bare number is still accepted as an answer.
  function looksLikePromptEcho(text, feature) {
    if (!feature) return false;
    var said = comparableSpeech(text);
    var prompt = comparableSpeech(feature.prompt);
    if (!said || !prompt) return false;
    var saidWords = said.split(" ");
    if (saidWords.length < 2) return false;
    var hasWord = saidWords.some(function (word) {
      return /[^\d\s]/.test(word);
    });
    if (!hasWord) return false;
    if (prompt.indexOf(said) !== -1) return true;
    var promptWords = Object.create(null);
    prompt.split(" ").forEach(function (word) { promptWords[word] = true; });
    var overlap = saidWords.filter(function (word) {
      return promptWords[word];
    }).length;
    return overlap / saidWords.length >= 0.8;
  }

  function matchChoice(text, feature) {
    var said = comparableSpeech(text);
    if (!said) return null;
    var best = null;
    var bestLength = 0;
    optionList(feature).forEach(function (option) {
      var candidates = [option.label, option.value].concat(option.aliases || []);
      candidates.forEach(function (candidate) {
        var phrase = comparableSpeech(candidate);
        if (!phrase) return;
        var matched = said === phrase ||
          (" " + said + " ").indexOf(" " + phrase + " ") !== -1;
        if (matched && phrase.length > bestLength) {
          best = option;
          bestLength = phrase.length;
        }
      });
    });
    return best;
  }

  function handleTranscript(text) {
    if (!args || !currentFeature()) return;
    var feature = currentFeature();
    var c = copy();
    listening = false;

    if (looksLikePromptEcho(text, feature)) {
      if (featureType(feature) === "choice") {
        showTransientMessage(c.invalidChoice || c.notUnderstood, true, true);
      } else {
        showTransientMessage(format(c.notUnderstood, {
          low: formatNumber(feature.min),
          high: formatNumber(feature.max)
        }), true, true);
      }
      return;
    }

    transcripts.push({ field: feature.key, text: text });

    if (featureType(feature) === "choice") {
      var option = matchChoice(text, feature);
      if (!option) {
        showTransientMessage(c.invalidChoice || c.notUnderstood, true, true);
        return;
      }
      values[feature.key] = String(option.value);
      transientMessage = "";
      retryCount = 0;
      saveGuideState();
      finishChoice(feature, option);
      return;
    }

    var parsed = window.AgroVoiceParser ? window.AgroVoiceParser.parseNumber(text) : null;
    if (parsed == null || !isFinite(parsed)) {
      showTransientMessage(format(c.notUnderstood, {
        low: formatNumber(feature.min),
        high: formatNumber(feature.max)
      }), true, true);
      return;
    }

    var span = feature.max - feature.min;
    var tolerance = Math.max(span * 0.02, 0.01);
    if (parsed < feature.min - tolerance || parsed > feature.max + tolerance) {
      showTransientMessage(format(c.outOfRange, {
        low: formatNumber(feature.min),
        high: formatNumber(feature.max)
      }), true, true);
      return;
    }

    var value = Math.min(Math.max(parsed, feature.min), feature.max);
    var decimals = Number.isInteger(feature.decimals) ? feature.decimals : 2;
    var factor = Math.pow(10, decimals);
    value = Math.round(value * factor) / factor;
    value = Math.min(Math.max(value, feature.min), feature.max);
    values[feature.key] = value;
    transientMessage = "";
    retryCount = 0;
    saveGuideState();
    finishNumeric(feature, value);
  }

  function finishChoice(feature, option) {
    var c = copy();
    var isLast = findNextMissing(currentStep + 1) === -1;
    cancelFlow();
    var token = flowToken;

    function afterReadback() {
      if (token !== flowToken) return;
      guideSpeaking = false;
      if (isLast) { finishGuide(); return; }
      if (autoRead && synthAvailable()) startGap(token);
      else moveToNextQuestion();
    }

    if (autoRead && synthAvailable()) {
      phase = "readback";
      updateGuideUI();
      speakText(format(c.valueSaved, {
        field: feature.label,
        value: option.label != null ? option.label : option.value
      }), {
        onState: function (on) { guideSpeaking = on; updateGuideUI(); },
        onDone: afterReadback
      });
    } else {
      afterReadback();
    }
  }

  function finishNumeric(feature, value) {
    var c = copy();
    var isLast = findNextMissing(currentStep + 1) === -1;
    cancelFlow();
    var token = flowToken;

    function afterReadback() {
      if (token !== flowToken) return;
      guideSpeaking = false;
      if (isLast) { finishGuide(); return; }
      if (autoRead && synthAvailable()) startGap(token);
      else moveToNextQuestion();
    }

    if (autoRead && synthAvailable()) {
      // Read the value back in full.  The step only advances (and, for the
      // last value, the result is only sent to Streamlit) once this finishes.
      phase = "readback";
      updateGuideUI();
      speakText(format(c.valueSaved, {
        field: feature.label,
        value: formatNumber(value)
      }), {
        onState: function (on) { guideSpeaking = on; updateGuideUI(); },
        onDone: afterReadback
      });
    } else {
      afterReadback();
    }
  }

  function sendResult() {
    if (!lastSentTs) {
      lastSentTs = Date.now();
      saveGuideState();
    }
    var payload = {
      status: "done",
      values: values,
      transcripts: transcripts,
      ts: lastSentTs,
      language: args.language
    };
    Streamlit.value(payload);
  }

  function showDoneUI() {
    if (!args) return;
    showOnly("doneView");
    var c = copy();
    setText("doneTitle", c.completeTitle || "");
    setText("doneText", c.completeText || "");
    setText("valuesHeardLabel", c.valuesHeard || "");
    var chipBox = $("valueChips");
    if (chipBox) {
      chipBox.innerHTML = "";
      args.features.forEach(function (feature) {
        if (!isFilled(feature)) return;
        var chip = document.createElement("button");
        chip.type = "button";
        chip.className = "voice-chip";
        chip.setAttribute("aria-label", (c.change || "Change") + " " + feature.label);

        var label = document.createElement("span");
        label.className = "voice-chip-label";
        label.textContent = feature.label;

        var value = document.createElement("span");
        value.className = "voice-chip-value";
        value.textContent = formatValue(feature, values[feature.key]);

        var action = document.createElement("span");
        action.className = "voice-chip-action";
        action.textContent = c.change || "";

        chip.appendChild(label);
        chip.appendChild(value);
        chip.appendChild(action);
        chip.addEventListener("click", function () { editField(feature.key); });
        chipBox.appendChild(chip);
      });
    }
    setText("recordAgainButton", c.recordAgain || "");
    scheduleHeight();
  }

  function editField(key) {
    if (!args || !args.features) return;
    var index = args.features.findIndex(function (feature) { return feature.key === key; });
    if (index < 0) return;
    haltAll();
    completed = false;
    currentStep = index;
    lastSentTs = 0;
    delete values[key];
    transientMessage = "";
    heardText = "";
    saveGuideState();
    updateGuideUI();
  }

  function resetGuide() {
    haltAll();
    values = {};
    transcripts = [];
    currentStep = 0;
    completed = false;
    lastSentTs = 0;
    transientMessage = "";
    heardText = "";
    clearGuideState();
    updateGuideUI();
  }

  function goBack() {
    if (!args || currentStep <= 0) return;
    haltAll();
    completed = false;
    currentStep -= 1;
    lastSentTs = 0;
    delete values[args.features[currentStep].key];
    transientMessage = "";
    heardText = "";
    saveGuideState();
    updateGuideUI();
  }

  function showBlocked(message) {
    showOnly("blockedView");
    setText("blockedText", message || copy().unsupported || "");
    setText("blockedTip", copy().tip || "");
    scheduleHeight();
  }

  function handleMicClick() {
    if (!args || mode !== "guide") return;
    if (listening) { stopListening(); return; }
    var feature = currentFeature();
    if (!feature) return;
    retryCount = 0;
    // During the read-back / pause, a tap means "skip ahead to the next question".
    if (phase === "readback" || phase === "gap") {
      cancelFlow();
      cancelSpeech();
      guideSpeaking = false;
      moveToNextQuestion();
      return;
    }
    // During the question itself, a tap means "skip the reading, I'm ready".
    if (guideSpeaking) {
      cancelFlow();
      cancelSpeech();
      beginListening();
      return;
    }
    askCurrentQuestion();
  }

  function initGuide() {
    var restored = loadGuideState();
    if (!SpeechRecognitionCtor) {
      showBlocked(copy().unsupported);
      return;
    }
    var allFilled = args.features.every(isFilled);
    if (completed && !allFilled) completed = false;
    if (!completed && allFilled) completed = true;
    if (!completed) {
      var missing = findNextMissing(0);
      currentStep = missing === -1 ? 0 : missing;
    }
    var toggle = $("readToggle");
    if (toggle) toggle.checked = autoRead;
    if (completed) {
      showDoneUI();
      // Restored after a page refresh: resend the same completion timestamp
      // so a fresh Streamlit session can refill its form.  A still-running
      // session ignores the duplicate timestamp.
      sendResult();
    } else {
      updateGuideUI();
      // A page refresh empties the browser's speech queue, so the mid-guide
      // question would silently disappear.  Re-ask the restored question
      // aloud (and reopen the microphone) after the panel has settled.
      if (restored && autoRead && synthAvailable()) {
        window.setTimeout(function () {
          if (!args || mode !== "guide" || completed || listening || guideSpeaking) return;
          askCurrentQuestion();
        }, RESUME_DELAY_MS);
      }
    }
  }

  // ----------------------------------------------------------------- speaker

  function updateSpeakerUI() {
    if (!args || mode !== "speak") return;
    showOnly("speakerView");
    var c = copy();
    var text = String(args.text || "");
    var idleLabel = args.button_label || c.play || "";
    var label = speakerSpeaking ? (c.stop || "") : (speakerEverPlayed ? (c.playAgain || "") : idleLabel);
    setText("playLabel", label);
    var status = speakerSpeaking ? (args.status_label || c.speaking || "") : (!synthAvailable() ? (c.ttsUnsupported || "") : "");
    setText("speakerStatus", status);
    setText("speechPreview", text);
    var button = $("playButton");
    if (button) {
      button.classList.toggle("is-playing", Boolean(speakerSpeaking));
      button.disabled = !synthAvailable() || !text;
    }
    scheduleHeight();
  }

  function playSpeech() {
    if (!args || mode !== "speak") return;
    var text = String(args.text || "");
    if (!text || !synthAvailable()) { updateSpeakerUI(); return; }
    speakerEverPlayed = true;
    speakerSpeaking = true;
    updateSpeakerUI();
    speakText(text, {
      rate: 0.92,
      onState: function (on) {
        speakerSpeaking = on;
        updateSpeakerUI();
      },
      onDone: function () {
        speakerSpeaking = false;
        speakerEverPlayed = true;
        updateSpeakerUI();
      }
    });
  }

  function maybeAutoSpeak() {
    if (!args || mode !== "speak" || !args.auto_speak) return;
    var id = String(args.speech_id || "");
    if (!id) return;
    var last = "";
    try { last = window.sessionStorage.getItem(LAST_AUTO_KEY) || ""; } catch (error) { /* ignore */ }
    if (id === last) return;
    try { window.sessionStorage.setItem(LAST_AUTO_KEY, id); } catch (error) { /* ignore */ }
    window.setTimeout(function () {
      if (!args || mode !== "speak" || String(args.speech_id || "") !== id) return;
      if (!speakerSpeaking) playSpeech();
    }, 450);
  }

  function initSpeaker() {
    updateSpeakerUI();
    maybeAutoSpeak();
  }

  function onArgsUpdated(previousArgs) {
    if (!args) return;
    document.documentElement.lang = args.language || "en";
    applyCompact();
    if (mode === "guide") {
      if (!SpeechRecognitionCtor) {
        showBlocked(copy().unsupported);
        return;
      }
      if (completed) showDoneUI();
      else updateGuideUI();
      return;
    }
    if (mode === "speak") {
      var newId = String(args.speech_id || "");
      if (newId !== speakerSpeechId) {
        if (speakerSpeaking) cancelSpeech();
        speakerSpeechId = newId;
        speakerEverPlayed = false;
        updateSpeakerUI();
        maybeAutoSpeak();
      } else {
        updateSpeakerUI();
      }
    }
  }

  function init() {
    initialized = true;
    mode = args.mode;
    document.documentElement.lang = args.language || "en";
    applyCompact();
    if (mode === "guide") {
      var mic = $("micButton");
      if (mic) mic.addEventListener("click", handleMicClick);
      var back = $("backButton");
      if (back) back.addEventListener("click", goBack);
      var restart = $("restartButton");
      if (restart) restart.addEventListener("click", resetGuide);
      var recordAgain = $("recordAgainButton");
      if (recordAgain) recordAgain.addEventListener("click", resetGuide);
      var readToggle = $("readToggle");
      if (readToggle) {
        readToggle.addEventListener("change", function () {
          autoRead = readToggle.checked;
          if (!autoRead) {
            cancelFlow();
            cancelSpeech();
            var feature = currentFeature();
            if (!completed && feature && isFilled(feature)) moveToNextQuestion();
          }
          saveGuideState();
          updateGuideUI();
        });
      }
      initGuide();
    } else if (mode === "speak") {
      speakerSpeechId = String(args.speech_id || "");
      var play = $("playButton");
      if (play) {
        play.addEventListener("click", function () {
          if (speakerSpeaking) {
            cancelSpeech();
            speakerSpeaking = false;
            updateSpeakerUI();
          } else {
            playSpeech();
          }
        });
      }
      initSpeaker();
    } else {
      showBlocked(copy().unsupported);
    }
    scheduleHeight();
  }

  window.addEventListener("message", function (event) {
    var data = event.data;
    if (!data || data.type !== "streamlit:render") return;
    var previous = args;
    args = data.args || {};
    if (!initialized) init();
    else onArgsUpdated(previous);
    scheduleHeight();
  });

  if (synthAvailable() && window.speechSynthesis.addEventListener) {
    window.speechSynthesis.addEventListener("voiceschanged", function () {
      if (mode === "speak") updateSpeakerUI();
    });
  }
  window.addEventListener("resize", scheduleHeight);
  if (typeof window.ResizeObserver !== "undefined") {
    new window.ResizeObserver(scheduleHeight).observe(document.body);
  }
  window.addEventListener("beforeunload", function () {
    if (synthAvailable()) {
      try { window.speechSynthesis.cancel(); } catch (error) { /* ignore */ }
    }
  });

  Streamlit.ready();
})();
