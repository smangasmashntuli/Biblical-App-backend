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
  private start() {
    const child = spawn('python', ['-u', 'scripture/search.py', '--preload'], {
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
    if (process.env.NODE_ENV !== 'test') this.start();
  }
  onModuleDestroy() {
    this.worker?.kill();
  }
  async find(message: string) {
    return this.request(message);
  }
  async findInChapter(
    message: string,
    chapter: { code: string; number: number },
    history: Array<{ role: 'user' | 'assistant'; content: string }>,
  ) {
    return this.request({ mode: 'chapter', message, chapter, history });
  }
  private async request(payload: string | object) {
    // One inference slot per CPU worker. Never queue private messages behind another reader.
    if (this.queue.length) {
      throw new HttpException('Guidance is busy', HttpStatus.TOO_MANY_REQUESTS);
    }
    if (!this.worker) this.start();
    const child = this.worker!;
    const line = await new Promise<string>((resolve) => {
      const timer = setTimeout(() => {
        child.kill();
        resolve('');
      }, 250000);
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
