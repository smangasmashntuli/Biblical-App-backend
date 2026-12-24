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

@Controller('messages')
export class MessagesController {
  constructor(private readonly scripture: ScriptureService) {}
  @Post()
  @HttpCode(200)
  @Header('Cache-Control', 'no-store')
  async receive(@Body('message') message: unknown) {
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
    return { received: true, result: await this.scripture.find(message) };
  }
}
