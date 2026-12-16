/* Small, dependency-free number parser for spoken farm readings.
 *
 * Browser speech engines normally return digits ("90", "6.5"), but can also
 * return spelled-out English numbers ("ninety") and digits from Indian
 * scripts.  This helper normalises all of those before the voice guide
 * validates the value against the dataset range.
 */
(function (root) {
  "use strict";

  // Map the digit glyphs used by the five supported languages to ASCII.
  var DIGITS = {
    "\u0966": "0", "\u0967": "1", "\u0968": "2", "\u0969": "3", "\u096a": "4",
    "\u096b": "5", "\u096c": "6", "\u096d": "7", "\u096e": "8", "\u096f": "9",
    "\u0c66": "0", "\u0c67": "1", "\u0c68": "2", "\u0c69": "3", "\u0c6a": "4",
    "\u0c6b": "5", "\u0c6c": "6", "\u0c6d": "7", "\u0c6e": "8", "\u0c6f": "9",
    "\u0be6": "0", "\u0be7": "1", "\u0be8": "2", "\u0be9": "3", "\u0bea": "4",
    "\u0beb": "5", "\u0bec": "6", "\u0bed": "7", "\u0bee": "8", "\u0bef": "9",
    "\u0ce6": "0", "\u0ce7": "1", "\u0ce8": "2", "\u0ce9": "3", "\u0cea": "4",
    "\u0ceb": "5", "\u0cec": "6", "\u0ced": "7", "\u0cee": "8", "\u0cef": "9"
  };

  var DECIMAL_WORDS = [
    "point", "dot", "decimal",
    "\u0926\u0936\u092e\u0932\u0935", "\u092a\u0949\u0907\u0902\u091f", // Hindi
    "\u0c2a\u0c3e\u0c2f\u0c3f\u0c02\u0c1f\u0c4d", "\u0c26\u0c36\u0c3e\u0c02\u0c36\u0c02", "\u0c2c\u0c3f\u0c02\u0c26\u0c41\u0c35\u0c41", // Telugu
    "\u0baa\u0bc1\u0bb3\u0bcd\u0bb3\u0bbf", "\u0baa\u0bbe\u0baf\u0bbf\u0ba8\u0bcd\u0b9f\u0bcd", // Tamil
    "\u0ca6\u0cb6\u0cae\u0cbe\u0c82\u0cb6", "\u0caa\u0cbe\u0caf\u0cbf\u0c82\u0c9f\u0ccd" // Kannada
  ];

  // Single digits spoken after a decimal word, for the cases where the speech
  // engine returns a native word instead of a digit ("6 दशमलव पाँच").
  var LOCALIZED_FRACTION_UNITS = {
    // Hindi
    "\u0936\u0942\u0928\u094d\u092f": "0", "\u091c\u0940\u0930\u094b": "0",
    "\u090f\u0915": "1", "\u0926\u094b": "2", "\u0924\u0940\u0928": "3",
    "\u091a\u093e\u0930": "4", "\u092a\u093e\u0901\u091a": "5",
    "\u092a\u093e\u0902\u091a": "5", "\u091b\u0939": "6", "\u091b\u0903": "6",
    "\u0938\u093e\u0924": "7", "\u0906\u0920": "8", "\u0928\u094c": "9",
    // Telugu
    "\u0c38\u0c41\u0c28\u0c4d\u0c28\u0c3e": "0", "\u0c12\u0c15\u0c1f\u0c3f": "1",
    "\u0c30\u0c46\u0c02\u0c21\u0c41": "2", "\u0c2e\u0c42\u0c21\u0c41": "3",
    "\u0c28\u0c3e\u0c32\u0c41\u0c17\u0c41": "4", "\u0c10\u0c26\u0c41": "5",
    "\u0c06\u0c30\u0c41": "6", "\u0c0f\u0c21\u0c41": "7",
    "\u0c0e\u0c28\u0c3f\u0c2e\u0c3f\u0c26\u0c3f": "8",
    "\u0c24\u0c4a\u0c2e\u0c4d\u0c2e\u0c3f\u0c26\u0c3f": "9",
    // Tamil
    "\u0baa\u0bc2\u0b9c\u0bcd\u0b9c\u0bbf\u0baf\u0bae\u0bcd": "0",
    "\u0baa\u0bc2\u0b9c\u0bcd\u0baf\u0bae\u0bcd": "0",
    "\u0b92\u0ba9\u0bcd\u0bb1\u0bc1": "1", "\u0b87\u0bb0\u0ba3\u0bcd\u0b9f\u0bc1": "2",
    "\u0bae\u0bc2\u0ba9\u0bcd\u0bb1\u0bc1": "3", "\u0ba8\u0bbe\u0ba9\u0bcd\u0b95\u0bc1": "4",
    "\u0b90\u0ba8\u0bcd\u0ba4\u0bc1": "5", "\u0b86\u0bb1\u0bc1": "6",
    "\u0b8f\u0bb4\u0bc1": "7", "\u0b8e\u0b9f\u0bcd\u0b9f\u0bc1": "8",
    "\u0b92\u0ba9\u0bcd\u0baa\u0ba4\u0bc1": "9",
    // Kannada
    "\u0cb6\u0cc2\u0ca8\u0ccd\u0caf": "0", "\u0c92\u0c82\u0ca6\u0cc1": "1",
    "\u0c8e\u0cb0\u0ca1\u0cc1": "2", "\u0cae\u0cc2\u0cb0\u0cc1": "3",
    "\u0ca8\u0cbe\u0cb2\u0ccd\u0c95\u0cc1": "4", "\u0c90\u0ca6\u0cc1": "5",
    "\u0c86\u0cb0\u0cc1": "6", "\u0c8f\u0cb3\u0cc1": "7",
    "\u0c8e\u0c82\u0c9f\u0cc1": "8", "\u0c92\u0c82\u0cac\u0ca4\u0ccd\u0ca4\u0cc1": "9"
  };

  var ONES = {
    zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6,
    seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12,
    thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16,
    seventeen: 17, eighteen: 18, nineteen: 19
  };
  var TENS = {
    twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60,
    seventy: 70, eighty: 80, ninety: 90
  };
  var SCALES = { hundred: 100, thousand: 1000, lakh: 100000, million: 1000000 };
  var NUMBER_WORDS = Object.assign({}, ONES, TENS, SCALES);
  NUMBER_WORDS.oh = 0;
  NUMBER_WORDS.nought = 0;

  // Words for the digits 0-9.  Speech engines often spell a decimal out as
  // separate digits ("point five six"), which must become ".56", not ".11".
  var DIGIT_WORDS = {
    zero: 0, one: 1, two: 2, three: 3, four: 4,
    five: 5, six: 6, seven: 7, eight: 8, nine: 9,
    oh: 0, nought: 0
  };

  function cleanNumberToken(token) {
    return String(token == null ? "" : token)
      .toLowerCase()
      .replace(/[^0-9a-z.\-]+/g, "")
      .replace(/\.$/, "");
  }

  function isNumericToken(token) {
    return /^-?\d+(?:\.\d+)?$/.test(token);
  }

  function isNumberWord(token) {
    return Object.prototype.hasOwnProperty.call(NUMBER_WORDS, token) ||
      token === "point" ||
      token === "and";
  }

  function normalize(text) {
    var value = String(text == null ? "" : text).toLowerCase();
    value = value.replace(/[\u0966-\u096f\u0c66-\u0c6f\u0be6-\u0bef\u0ce6-\u0cef]/g, function (glyph) {
      return DIGITS[glyph] || glyph;
    });
    // Speech engines sometimes hyphenate number words ("twenty-five").
    value = value.replace(/([a-z])-([a-z])/g, "$1 $2");
    DECIMAL_WORDS.forEach(function (word) {
      value = value.split(word).join(" point ");
    });
    // Convert every native digit word that follows a decimal marker, so
    // "22 point पाँच छह" becomes "22 point 5 6" and is joined below.  The old
    // code only converted the first word, which silently dropped the rest of
    // the fraction (especially noticeable for two-decimal values like
    // rainfall).
    var tokens = value.trim().split(/\s+/);
    var i;
    var j;
    for (i = 0; i < tokens.length; i += 1) {
      if (tokens[i] !== "point") continue;
      for (j = i + 1; j < tokens.length; j += 1) {
        var clean = tokens[j].replace(/[.,!?;:\u0964]+$/g, "");
        var digit = LOCALIZED_FRACTION_UNITS[clean];
        if (digit == null) break;
        tokens[j] = digit;
      }
    }
    return tokens.join(" ").replace(/(\d),(?=\d{3}\b)/g, "$1");
  }

  function integerWordsToNumber(words) {
    var total = 0;
    var current = 0;
    var sawNumber = false;
    words.forEach(function (word) {
      if (word === "and") return;
      if (word === "point") return;
      if (Object.prototype.hasOwnProperty.call(ONES, word)) {
        current += ONES[word];
        sawNumber = true;
      } else if (Object.prototype.hasOwnProperty.call(TENS, word)) {
        current += TENS[word];
        sawNumber = true;
      } else if (word === "hundred") {
        current = (current || 1) * 100;
        sawNumber = true;
      } else if (word === "thousand" || word === "lakh" || word === "million") {
        total += (current || 1) * SCALES[word];
        current = 0;
        sawNumber = true;
      }
    });
    return sawNumber ? total + current : null;
  }

  function hasScaleWord(parts) {
    return parts.some(function (part) {
      return part.word === "hundred" || part.word === "thousand" ||
        part.word === "lakh" || part.word === "million";
    });
  }

  function hasTensWord(parts) {
    return parts.some(function (part) {
      return Object.prototype.hasOwnProperty.call(TENS, part.word);
    });
  }

  function wholePartsToText(parts) {
    if (!parts.length) return "0";
    var words = [];
    var digitText = "";
    var digitTotal = 0;
    var onlyDigits = true;
    parts.forEach(function (part) {
      if (part.digit != null) {
        digitText += part.digit;
        digitTotal += Number(part.digit) || 0;
      } else {
        onlyDigits = false;
        words.push(part.word);
      }
    });
    if (onlyDigits) return digitText;
    var value = integerWordsToNumber(words);
    if (value == null) value = 0;
    return String(value + digitTotal);
  }

  function fractionPartsToText(parts) {
    if (!parts.length) return "0";
    // Spoken decimals are usually digit-by-digit ("five six" -> .56).  Only
    // fall back to adding words ("twenty five" -> .25) when a part is not a
    // single digit.
    var onlyDigitLike = true;
    var digitLikeText = "";
    parts.forEach(function (part) {
      if (part.digit != null) {
        digitLikeText += part.digit;
      } else if (Object.prototype.hasOwnProperty.call(DIGIT_WORDS, part.word)) {
        digitLikeText += String(DIGIT_WORDS[part.word]);
      } else {
        onlyDigitLike = false;
      }
    });
    if (onlyDigitLike) return digitLikeText;

    var words = [];
    var digitTotal = 0;
    parts.forEach(function (part) {
      if (part.digit != null) {
        digitTotal += Number(part.digit) || 0;
      } else if (Object.prototype.hasOwnProperty.call(DIGIT_WORDS, part.word)) {
        digitTotal += DIGIT_WORDS[part.word];
      } else {
        words.push(part.word);
      }
    });
    var value = integerWordsToNumber(words);
    if (value == null) value = 0;
    return String(value + digitTotal);
  }

  // Turn phrases such as "ninety point five six", "200 point five" or
  // "one hundred and forty" into numeric strings.  Digits and words can be
  // mixed because speech engines are inconsistent about spelling numbers.
  function replaceEnglishWords(text) {
    var tokens = String(text == null ? "" : text)
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    var output = [];
    var index = 0;

    while (index < tokens.length) {
      var startToken = cleanNumberToken(tokens[index]);
      if (!isNumberWord(startToken) && !isNumericToken(startToken)) {
        output.push(tokens[index]);
        index += 1;
        continue;
      }
      if (startToken === "and") {
        output.push(tokens[index]);
        index += 1;
        continue;
      }

      var whole = [];
      var fraction = [];
      var hasPoint = false;
      var cursor = index;
      var consumed = false;

      while (cursor < tokens.length) {
        var token = cleanNumberToken(tokens[cursor]);

        if (token === "point") {
          if (hasPoint) break;
          hasPoint = true;
          consumed = true;
          cursor += 1;
          continue;
        }

        if (token === "and") {
          // Keep "and" inside a spoken number ("one hundred and two"), but
          // treat it as a separator between two readings ("20.21 and 298.56").
          if (!hasPoint && whole.length && (hasScaleWord(whole) || hasTensWord(whole))) {
            consumed = true;
            cursor += 1;
            continue;
          }
          break;
        }

        if (isNumericToken(token)) {
          if (hasPoint) {
            fraction.push({ digit: token });
            consumed = true;
            cursor += 1;
            continue;
          }
          var nextToken = cursor + 1 < tokens.length
            ? cleanNumberToken(tokens[cursor + 1])
            : "";
          if (!whole.length || nextToken === "point") {
            whole.push({ digit: token });
            consumed = true;
            cursor += 1;
            continue;
          }
          break;
        }

        if (isNumberWord(token)) {
          if (hasPoint) fraction.push({ word: token });
          else whole.push({ word: token });
          consumed = true;
          cursor += 1;
          continue;
        }

        break;
      }

      if (!consumed) {
        output.push(tokens[index]);
        index += 1;
        continue;
      }

      output.push(
        hasPoint
          ? wholePartsToText(whole) + "." + fractionPartsToText(fraction)
          : wholePartsToText(whole)
      );
      index = cursor;
    }

    return output.join(" ");
  }

  function extractNumbers(text) {
    var normalized = normalize(text);
    // If an unsupported word sits directly before a decimal marker, do not
    // silently accept just the fractional part.  For example, "छह point 5"
    // would otherwise be read as 0.5 instead of 6.5.
    var tokens = normalized.split(/\s+/).filter(Boolean);
    var i;
    for (i = 1; i < tokens.length; i += 1) {
      if (tokens[i] !== "point") continue;
      var lead = cleanNumberToken(tokens[i - 1]);
      if (!isNumberWord(lead) && !isNumericToken(lead)) return [];
    }
    var value = replaceEnglishWords(normalized);
    // Join any remaining "90 point 5" forms that use bare digits.
    value = value.replace(/(\d)\s*point\s*(\d+)/g, "$1.$2");
    var matches = value.match(/-?\d+(?:\.\d+)?/g) || [];
    return matches.map(Number).filter(function (number) {
      return isFinite(number);
    });
  }

  // The first number in the answer is the reading.  This handles "my
  // nitrogen is 90" and "90, I think" identically.
  function parseNumber(text) {
    var numbers = extractNumbers(text);
    return numbers.length ? numbers[0] : null;
  }

  var api = {
    normalize: normalize,
    extractNumbers: extractNumbers,
    parseNumber: parseNumber,
    replaceEnglishWords: replaceEnglishWords
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AgroVoiceParser = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
