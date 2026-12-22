// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

use std::{cell::Cell, ops::{Deref, DerefMut}};

use super::{PageCopier, Result, Transfers};

/// A test fixture owns the buffers behind borrowed CUDA addresses. A timeout or
/// panic is not proof that the last worker stopped using them.
#[derive(Default)]
pub(super) struct DrainProof(Cell<bool>);

impl DrainProof {
    pub(super) fn hold<T>(&self, value: T) -> Backing<'_, T> {
        Backing { proof: self, value: Some(value) }
    }

    pub(super) fn finish(&self, clients: &mut [&mut Transfers]) -> Result<()> {
        for client in clients {
            client.close()?;
        }
        self.0.set(true);
        Ok(())
    }
}

pub(super) struct Backing<'a, T> {
    proof: &'a DrainProof,
    value: Option<T>,
}

impl<T> Deref for Backing<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value.as_ref().unwrap()
    }
}

impl<T> DerefMut for Backing<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.value.as_mut().unwrap()
    }
}

impl<T> Drop for Backing<'_, T> {
    fn drop(&mut self) {
        if !self.proof.0.get() {
            std::mem::forget(self.value.take());
        }
    }
}
