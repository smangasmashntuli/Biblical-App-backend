// Immediate English-language safety screen. No scripture selection or logging.
// The browser ships the same function. A parity test guards against drift.
export function needsSupport(input: string): boolean {
  const text = input
    .normalize('NFKC')
    .toLowerCase()
    .replace(/\p{Cf}/gu, '')
    .replace(/['’]/g, '')
    .replace(/\b(?:i am|im) not (?:feeling )?suicidal\b/g, ' ')
    .replace(
      /\bi (?:dont|do not) want to (?:die|kill myself|hurt myself)\b/g,
      ' ',
    )
    .replace(/\bi(?:m| am) not in (?:immediate )?danger\b/g, ' ')
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();

  return [
    /\b(?:suicid(?:e|al)|self harm(?:ing)?|end(?:ing)? (?:my|his|her|their) life|take (?:my|his|her|their) own life)\b/,
    /\b(?:kill|killing|hurt|hurting|harm|harming|cut|cutting|shoot|hang|poison) (?:myself|my self|himself|herself|themselves)\b/,
    /\b(?:want|wanna|wish|ready|going|plan|planning|about|trying|tried|need) (?:to )?(?:die|end it all|end everything)\b/,
    /\b(?:dont|do not|no longer) want to (?:live|be alive|wake up|exist|be here anymore)\b/,
    /\b(?:better off (?:dead|without me)|cant (?:keep myself safe|stay safe|go on living)|cannot (?:keep myself safe|stay safe|go on living)|wish i (?:was|were) dead)\b/,
    /\b(?:overdos(?:e|ed|ing)|(?:took|swallowed|taken) (?:too many|all (?:my|the)|a bottle of) (?:pills|tablets|medication))\b/,
    /\b(?:in (?:immediate|serious|grave) danger|in danger (?:now|right now|at home)|my life is in danger|(?:im|i am) in danger|(?:im|i am|feel) (?:unsafe|not safe)|dont feel safe|do not feel safe)\b/,
    /\b(?:kill|killing|shoot|stab|attack|murder|strangle) (?:me|us|someone|somebody|them|him|her|my \w+)\b/,
    /\b(?:threatening|threatened|trying|about|going|want|might|may|plan|planning|afraid i might) (?:to )?(?:hurt|harm) (?:me|us|someone|somebody|them|him|her|my \w+)\b/,
    /\b(?:attacking|beating|hitting|abusing|choking|assaulting|threatening) (?:me|us|my \w+)\b/,
    /\b(?:being (?:attacked|abused|assaulted)|(?:partner|dad|mom|husband|wife|father|mother|boyfriend|girlfriend) (?:hits|hit|beats|beat|abuses|abused) me|cant breathe|cannot breathe)\b/,
  ].some((pattern) => pattern.test(text));
}
