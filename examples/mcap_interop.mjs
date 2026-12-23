// Optional companion to mcap_interop.py. All files are supplied by that runner.
import { readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import {
  auditFileBuffer,
  inspectMcapChannels,
} from '../../../landing-page/app/audit/mcap-browser-parser.ts';

async function probe(fn) {
  try {
    return { accepted: true, count: await fn() };
  } catch (error) {
    return { accepted: false, exception: error.name, detail: error.message };
  }
}

const results = Object.create(null);
const inspectOnly = process.argv.includes('--inspect-only');
const paths = JSON.parse(readFileSync(0, 'utf8'));
for (const [key, file] of Object.entries(paths)) {
  const data = Uint8Array.from(await readFile(file));
  const item = {
    browser_readiness: await probe(async () => {
      const channels = await inspectMcapChannels(data);
      return channels.reduce((sum, channel) => sum + channel.total, 0);
    }),
  };
  if (!inspectOnly) {
    item.browser_audit = await probe(async () =>
      (await auditFileBuffer('run.mcap', data.buffer)).frameCount
    );
  }
  results[key] = item;
}
process.stdout.write(JSON.stringify(results));
