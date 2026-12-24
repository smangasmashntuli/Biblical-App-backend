import { needsSupport } from './safety.js';
import { ScriptureService } from './scripture.service.js';
import {
  BadRequestException,
  Body,
  Controller,
  Header,
  HttpCode,
  Post,
} from '@nestjs/common';

type ChatTurn = { role: 'user' | 'assistant'; content: string };

function isChatTurn(value: unknown): value is ChatTurn {
  return (
    !!value &&
    typeof value === 'object' &&
    'role' in value &&
    (value.role === 'user' || value.role === 'assistant') &&
    'content' in value &&
    typeof value.content === 'string' &&
    value.content.length <= 2000
  );
}

@Controller('messages')
export class MessagesController {
  constructor(private readonly scripture: ScriptureService) {}
  @Post()
  @HttpCode(200)
  @Header('Cache-Control', 'no-store')
  async receive(@Body() body: unknown) {
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      throw new BadRequestException('Invalid request.');
    }
    const payload = body as {
      message?: unknown;
      chapter?: unknown;
      history?: unknown;
    };
    const message = payload.message;
    if (
      typeof message !== 'string' ||
      !/[^\p{White_Space}\p{C}\p{M}]/u.test(message)
    ) {
      throw new BadRequestException('Please enter a message.');
    }

    if (needsSupport(message))
      return { received: true, result: { kind: 'support' } };
    if (message.length > 2000)
      throw new BadRequestException('Message too long');
    if (payload.chapter !== undefined) {
      const chapter = payload.chapter;
      if (
        !chapter ||
        typeof chapter !== 'object' ||
        Array.isArray(chapter) ||
        !('code' in chapter) ||
        typeof chapter.code !== 'string' ||
        !/^[A-Z0-9]{3}$/.test(chapter.code) ||
        !('number' in chapter) ||
        typeof chapter.number !== 'number' ||
        !Number.isInteger(chapter.number) ||
        chapter.number < 1 ||
        chapter.number > 200
      ) {
        throw new BadRequestException('Invalid chapter.');
      }
      const history = payload.history ?? [];
      if (
        !Array.isArray(history) ||
        history.length > 8 ||
        !history.every(isChatTurn) ||
        history.reduce((length, turn) => length + turn.content.length, 0) >
          4000
      ) {
        throw new BadRequestException('Invalid chat history.');
      }
      return {
        received: true,
        result: await this.scripture.findInChapter(
          message,
          { code: chapter.code, number: chapter.number },
          history,
        ),
      };
    }
    return { received: true, result: await this.scripture.find(message) };
  }
}
