import { NestFactory } from '@nestjs/core';
import type { Request, Response, NextFunction } from 'express';
import { AppModule } from './app.module.js';

async function bootstrap() {
  const app = await NestFactory.create(AppModule);
  // Apply before body parsing so failures and validation errors are private too.
  app.use('/messages', (_req: Request, res: Response, next: NextFunction) => {
    res.setHeader('Cache-Control', 'no-store');
    next();
  });
  await app.listen(
    process.env.PORT ?? process.env.BIBLE_API_PORT ?? 3011,
    process.env.BIBLE_BIND ?? '127.0.0.1',
  );
}
await bootstrap();
