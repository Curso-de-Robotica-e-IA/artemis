import { drawActionCoordinatesOnOverlay, unwrapTraceAction } from './image-overlay.util';
import { getActionCoords, getActionTargetText } from './action-formatter.util';

// Trace records as the DataEngine publishes them in `generic_tools`.
const PRO_TAP_TRACE = {
  trace_id: 'pro-tap',
  type: 'action',
  name: 'tap',
  timestamp: 1788478482.05,
  status: 'success',
  payload: {
    action: {
      action: 'tap',
      coordinates: [922, 1710],
      coordinate_space: 'pixel',
      normalized_coordinates: [854, 705],
      target_text: 'YouTube'
    },
    success: true,
    post_screenshot: null
  }
};

const FLASH_CLICK_TRACE = {
  trace_id: 'flash-click',
  type: 'action',
  name: 'click',
  timestamp: 1788478305.12,
  status: 'success',
  payload: {
    args: { target: [618, 705], target_text: '相册' },
    result: '{"outcome": "Clicked"}'
  }
};

function fakeImage(): HTMLImageElement {
  return { naturalWidth: 1080, naturalHeight: 2424 } as unknown as HTMLImageElement;
}

describe('unwrapTraceAction', () => {
  it('flattens a Pro action trace (payload.action)', () => {
    const act = unwrapTraceAction(PRO_TAP_TRACE);
    expect(act.action).toBe('tap');
    expect(act.normalized_coordinates).toEqual([854, 705]);
    expect(act.target_text).toBe('YouTube');
    expect(act.trace_id).toBe('pro-tap');
    expect(act.timestamp).toBe(1788478482.05);
  });

  it('flattens a Flash action trace (payload.args)', () => {
    const act = unwrapTraceAction(FLASH_CLICK_TRACE);
    expect(act.action).toBe('click');
    expect(act.target).toEqual([618, 705]);
    expect(act.args.target).toEqual([618, 705]);
  });

  it('passes plain action objects through untouched', () => {
    const plain = { action: 'tap', normalized_coordinates: [10, 20] };
    expect(unwrapTraceAction(plain)).toBe(plain);
  });
});

describe('drawActionCoordinatesOnOverlay', () => {
  it('draws the tap marker for a Pro action trace', () => {
    const overlay = document.createElement('div');
    drawActionCoordinatesOnOverlay(fakeImage(), overlay, PRO_TAP_TRACE);
    const marker = overlay.querySelector('.action-point-marker') as HTMLElement;
    expect(marker).not.toBeNull();
    expect(marker.style.left).toBe('85.4%');
    expect(marker.style.top).toBe('70.5%');
  });

  it('draws the tap marker for a Flash action trace', () => {
    const overlay = document.createElement('div');
    drawActionCoordinatesOnOverlay(fakeImage(), overlay, FLASH_CLICK_TRACE);
    expect(overlay.querySelector('.action-point-marker')).not.toBeNull();
  });
});

describe('action card details from trace records', () => {
  it('reads coordinates and target text from a Pro action trace', () => {
    expect(getActionCoords(PRO_TAP_TRACE)).toContain('854');
    expect(getActionTargetText(PRO_TAP_TRACE)).toBe('YouTube');
  });

  it('draws a point marker rather than a line for release_drag_and_hold', () => {
    const overlay = document.createElement('div');
    drawActionCoordinatesOnOverlay(fakeImage(), overlay, {
      action: 'release_drag_and_hold',
      normalized_coordinates: [500, 100],
      target_description: 'Remove zone'
    });
    const marker = overlay.querySelector('.action-point-marker') as HTMLElement;
    expect(marker).not.toBeNull();
    expect(marker.style.left).toBe('50%');
    expect(marker.style.top).toBe('10%');
  });

  it('respects coordinate_space pixel when coordinates are below 1000', () => {
    const img = { naturalWidth: 1220, naturalHeight: 2712 } as unknown as HTMLImageElement;

    const tapOverlay = document.createElement('div');
    drawActionCoordinatesOnOverlay(img, tapOverlay, {
      action: 'tap',
      coordinates: [334, 660],
      coordinate_space: 'pixel'
    });
    const tapMarker = tapOverlay.querySelector('.action-point-marker') as HTMLElement;
    expect(tapMarker).not.toBeNull();
    expect(parseFloat(tapMarker.style.left)).toBeCloseTo((334 / 1220) * 100, 1);
    expect(parseFloat(tapMarker.style.top)).toBeCloseTo((660 / 2712) * 100, 1);

    const seqOverlay = document.createElement('div');
    drawActionCoordinatesOnOverlay(img, seqOverlay, {
      action: 'click_sequence',
      sequence: [[334, 660], [500, 800]],
      coordinate_space: 'pixel'
    });
    const seqMarkers = seqOverlay.querySelectorAll('.action-point-marker');
    expect(seqMarkers.length).toBe(2);
    expect(parseFloat((seqMarkers[0] as HTMLElement).style.left)).toBeCloseTo((334 / 1220) * 100, 1);
    expect(parseFloat((seqMarkers[0] as HTMLElement).style.top)).toBeCloseTo((660 / 2712) * 100, 1);

    const swipeOverlay = document.createElement('div');
    drawActionCoordinatesOnOverlay(img, swipeOverlay, {
      action: 'swipe',
      coordinates: [334, 660, 334, 900],
      coordinate_space: 'pixel'
    });
    const line = swipeOverlay.querySelector('svg line') as SVGLineElement;
    expect(line).not.toBeNull();
    expect(parseFloat(line.getAttribute('x1') || '0')).toBeCloseTo((334 / 1220) * 100, 1);
    expect(parseFloat(line.getAttribute('y1') || '0')).toBeCloseTo((660 / 2712) * 100, 1);
  });
});
