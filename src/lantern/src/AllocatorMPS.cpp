#include <iostream>
#define LANTERN_BUILD
#include <ATen/mps/MPSAllocatorInterface.h>
#include <torch/torch.h>
#include "AllocatorUtils.h"

namespace at {
namespace mps {

class MPSGarbageCollectorCallback : virtual public at::mps::IMpsAllocatorCallback {
    public:
    MPSGarbageCollectorCallback() = default;
    ~MPSGarbageCollectorCallback() = default;
    void executeMPSAllocatorCallback(void* ptr, EventType event) override {
     switch (event)
     {
        case EventType::ALLOCATED:
        // seems to be currently unreachable
            break;
        case EventType::RECYCLED:
        // seems to be currently unreachable
            break;
        case EventType::FREED:
        // caling gc here will deadlock.
            break;
        case EventType::RELEASED:
        // this is never used currently.
            break;
        case EventType::ALLOCATION_FAILED:
        // we want to call the gc in this situation:
        // https://github.com/pytorch/pytorch/blob/b37a50afda55c5b73298016d10fca1f8c6f65055/aten/src/ATen/mps/MPSAllocator.mm#L211C44-L211C78
            (*call_r_gc)(true);
            wait_for_gc();
            break;
        default:
            break;
     }
    }
};

REGISTER_MPS_ALLOCATOR_CALLBACK("gc", MPSGarbageCollectorCallback);

}}

