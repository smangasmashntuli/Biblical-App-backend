import { ScriptureService } from '../src/messages/scripture.service.js';
import { Test, TestingModule } from '@nestjs/testing';
import { INestApplication } from '@nestjs/common';
import request from 'supertest';
import { App } from 'supertest/types.js';
import { AppModule } from './../src/app.module.js';

describe('AppController (e2e)', () => {
  let app: INestApplication<App>;

  beforeEach(async () => {
    const moduleFixture: TestingModule = await Test.createTestingModule({
      imports: [AppModule],
    })
      .overrideProvider(ScriptureService)
      .useValue({
        find: async () => ({ kind: 'clarify' }),
        findInChapter: async () => ({ kind: 'chapter_answer' }),
      })
      .compile();

    app = moduleFixture.createNestApplication();
    await app.init();
  });

  it('/ (GET)', () => {
    return request(app.getHttpServer())
      .get('/')
      .expect(200)
      .expect('Hello World!');
  });

  it('accepts an anonymous message without echoing it', () =>
    request(app.getHttpServer())
      .post('/messages')
      .send({ message: 'I feel lost' })
      .expect('Cache-Control', 'no-store')
      .expect(200, { received: true, result: { kind: 'clarify' } }));

  it('sends chapter and recent conversation context to chapter chat', async () => {
    const spy = vi
      .spyOn(app.get(ScriptureService), 'findInChapter')
      .mockResolvedValue({ kind: 'chapter_answer' });
    await request(app.getHttpServer())
      .post('/messages')
      .send({
        message: 'What does this chapter say about hope?',
        chapter: { code: 'GEN', number: 1 },
        history: [{ role: 'user', content: 'I feel uncertain.' }],
      })
      .expect(200, {
        received: true,
        result: { kind: 'chapter_answer' },
      });
    expect(spy).toHaveBeenCalledWith(
      'What does this chapter say about hope?',
      { code: 'GEN', number: 1 },
      [{ role: 'user', content: 'I feel uncertain.' }],
    );
  });

  it('rejects malformed chapter chat requests', () =>
    request(app.getHttpServer())
      .post('/messages')
      .send({
        message: 'What does this chapter say?',
        chapter: { code: 'INVALID', number: 1 },
      })
      .expect(400));

  it('rejects oversized chapter chat history', () =>
    request(app.getHttpServer())
      .post('/messages')
      .send({
        message: 'What does this chapter say?',
        chapter: { code: 'GEN', number: 1 },
        history: Array.from({ length: 9 }, () => ({
          role: 'user',
          content: 'Earlier question',
        })),
      })
      .expect(400));

  it.each(['', '  \n\t', '\u200B', null, 12, {}, undefined])(
    'rejects invalid input %j',
    async (message) => {
      await request(app.getHttpServer())
        .post('/messages')
        .send({ message })
        .expect(400);
    },
  );
  it('returns urgent support without calling retrieval or generation', async () => {
    const spy = vi
      .spyOn(app.get(ScriptureService), 'find')
      .mockRejectedValue(new Error('Offline'));
    await request(app.getHttpServer())
      .post('/messages')
      .send({ message: 'I am in immediate danger of harming myself' })
      .expect('Cache-Control', 'no-store')
      .expect(200, { received: true, result: { kind: 'support' } });
    expect(spy).not.toHaveBeenCalled();
  });
  afterEach(async () => {
    await app.close();
  });
});
