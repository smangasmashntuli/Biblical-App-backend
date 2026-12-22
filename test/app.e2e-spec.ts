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
      .useValue({ find: async () => ({ kind: 'clarify' }) })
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
