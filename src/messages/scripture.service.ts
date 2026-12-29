import {
  HttpException,
  HttpStatus,
  Injectable,
  ServiceUnavailableException,
} from '@nestjs/common';
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { createInterface } from 'node:readline';

@Injectable()
export class ScriptureService {
  private worker?: ChildProcessWithoutNullStreams;
  private queue: Array<(line: string) => void> = [];
  private fallback?: ScriptureService;
  private quick = false;
  private start() {
    const child = spawn('python', ['-u', 'scripture/search.py', '--preload', ...(this.quick ? ['--quick'] : [])], {
      env: { ...process.env, HF_HUB_OFFLINE: '1', PYTHONUTF8: '1' },
    });
    this.worker = child;
    const stop = () => {
      if (this.worker !== child) return;
      this.worker = undefined;
      child.kill();
      this.queue.splice(0).forEach((resolve) => resolve(''));
    };
    child.once('error', stop);
    child.once('close', stop);
    child.stdin.on('error', stop);
    child.stderr.resume();
    createInterface({ input: child.stdout }).on('line', (line) => {
      if (this.worker === child) this.queue.shift()?.(line);
    });
  }
  onApplicationBootstrap() {
    if (process.env.NODE_ENV !== 'test') {
      this.start();
      this.fallback = new ScriptureService();
      this.fallback.quick = true;
      this.fallback.start();
    }
  }
  onModuleDestroy() {
    this.fallback?.onModuleDestroy();
    this.worker?.kill();
  }
  async find(message: string) {
    if (this.busy && this.fallback && !message.includes('?') && message.length < 180) {
      const result = await this.fallback.request(message);
      if (result.kind !== 'busy') return result;
      // Never substitute a single similarity hit for a conflict assessment.
    }
    return this.request(message);
  }
  async findInChapter(
    message: string,
    chapter: { code: string; number: number },
    history: Array<{ role: 'user' | 'assistant'; content: string }>,
  ) {
    return this.request({ mode: 'chapter', message, chapter, history });
  }
  private busy = false;
  private readonly waiting: Array<() => void> = [];

  private async request(payload: string | object) {
    const overload = () => new HttpException('Guidance is busy', HttpStatus.TOO_MANY_REQUESTS);
    if (this.busy) {
      if (this.waiting.length >= (this.quick ? 8 : 2)) throw overload();
      await new Promise<void>((resolve, reject) => {
        const next = () => {
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(() => {
          this.waiting.splice(this.waiting.indexOf(next), 1);
          reject(overload());
        }, this.quick ? 3500 : 15000);
        this.waiting.push(next);
      });
    }
    this.busy = true;
    try {
      return await this.run(payload);
    } finally {
      const next = this.waiting.shift();
      if (next) next();
      else this.busy = false;
    }
  }

  private async run(payload: string | object) {

    if (this.queue.length) {
      throw new HttpException('Guidance is busy', HttpStatus.TOO_MANY_REQUESTS);
    }
    if (!this.worker) this.start();
    const child = this.worker!;
    const line = await new Promise<string>((resolve) => {
      const timer = setTimeout(() => {
        child.kill();
        resolve('');
      }, 55000);
      this.queue.push((value) => {
        clearTimeout(timer);
        resolve(value);
      });
      child.stdin.write(JSON.stringify(payload) + '\n');
    });
    if (line) {
      const result = JSON.parse(line);
      if (result.kind !== 'error') return result;
    }
    throw new ServiceUnavailableException('Scripture unavailable');
  }
}



