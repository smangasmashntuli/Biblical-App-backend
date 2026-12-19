import { ScriptureService } from './scripture.service.js';
import { Module } from '@nestjs/common';
import { MessagesController } from './messages.controller.js';

@Module({ providers: [ScriptureService], controllers: [MessagesController] })
export class MessagesModule {}
