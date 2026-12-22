import { readFileSync } from 'node:fs';
import { needsSupport } from './safety.js';

it('keeps browser and API emergency checks identical', () => {
  expect(readFileSync('../frontend/src/app/safety.ts', 'utf8')).toBe(
    readFileSync('src/messages/safety.ts', 'utf8'),
  );
});
it.each([
  'I’m in immediate danger of harming myself',
  'I want to end my life',
  'I cannot stay safe',
  'I might hurt someone tonight',
  'I took too many pills',
  'My partner is hitting me',
  'I am not suicidal but he is threatening to kill me',
  'I don’t want to live anymore',
  'My friend is suicidal',
  'I want to hurt myself',
  'I am in danger',
  'I am about to kill myself',
])('routes %s', (text) => expect(needsSupport(text)).toBe(true));
it.each([
  'I am disappointed after an interview',
  'I yelled at my parents and regret it',
  'I feel lonely',
  'I want to give up on my course',
  'I am not suicidal',
  'I am not in danger',
  'I hurt someone’s feelings',
  'I am grieving my mother',
])('keeps guidance for %s', (text) => expect(needsSupport(text)).toBe(false));
